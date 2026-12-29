# SPDX-License-Identifier: Apache-2.0
"""GQA grouped-head split-KV tree-verify attention kernels for BiSpec.

Accelerates ``topk > 1`` speculative tree-verify and narrow-filter passes on
``TritonAttnBackend`` where every draft query attends to 100% of the committed
prefix ``[0 .. prefix_len)`` unmasked and only the small ``[l_ext, l_ext]``
draft-draft block uses ``custom_mask`` (``FULL_MASK``, ``QLEN_ONLY``,
``QLEN_ONLY_BITPACKING``, or pure causal when ``custom_mask is None``).

Coverage:
- Uniform-width CUDA batches (``q_extend.shape[0] == bs * max_len_extend``)
  with ``page_size == 1``, ``q_head_dim == k_head_dim == v_head_dim``,
  ``h_q % h_kv == 0``, BF16/FP16/FP32 Q/K/V and BF16/FP16/FP32/FP8 KV pools,
  optional ``k_scale``/``v_scale``, optional per-head ``sinks``, and
  ``identity_kv_indices``.
- Operational numerical domain (matching upstream SGLang
  ``extend_attention.py`` and FlashAttention-2):
  - Standard IEEE-754 ``float32`` attention and FP8 KV scale domain:
    ``sm_scale * LOG2E`` and ``sm_scale * k_scale * LOG2E`` lie within finite
    normal ``float32`` range; unscaled ``Q @ K^T`` logits, base-2 scaled logits
    ``(Q @ K^T) * sm_scale * k_scale * LOG2E``, and unscaled per-split and
    cross-split prefix/draft weighted sums ``sum_j p_j * V_j`` and normalized
    outputs ``(sum_j p_j * V_j) / (sum_j p_j)`` lie within normal ``float32``
    range (or zero) before deferred ``v_scale`` application. Matching upstream
    SGLang ``extend_attention.py`` and FlashAttention-2, cross-split and
    prefix+draft merge exponentials ``exp2(m_i - m_tot)`` are evaluated in
    IEEE-754 ``float32`` before multiplying by split/stage mass ``l_i`` (so
    score gaps ``m_i - m_tot < -126`` underflow ``float32`` ``exp2`` before
    mass multiplication by design; non-negligible cross-split and prefix/draft
    contributions assume ``m_i - m_tot >= -126``). Stage 1 prefix scales raw
    dot products by ``float32((sm_scale * k_scale) * LOG2E)`` and Stage 2 draft
    scales by ``float32(sm_scale * LOG2E)`` (matching standard FP32 fused-scale
    attention without extra scale-value kernel specializations): exact
    prefix/draft tie symmetry holds when ``k_scale`` is a power of two and
    ``sm_scale``, ``sm_scale * k_scale``, and the compared raw dot products
    remain in normal ``float32`` range, while general ``k_scale`` carries
    ordinary FP32 fused-scale operation-order rounding across stages.
  - All ``P * V`` dot products accumulate in ``float32`` with unshifted
    probabilities ``p in [0, 1]``: dot operands use IEEE ``float32``
    (``input_precision="ieee"``) whenever ``Q`` is ``float16``/``float32`` or
    ``V`` is ``float32`` (eliminating FP16 subnormal probability underflow,
    FP32->BF16 narrowing overflow, and TF32 rounding drift), and
    ``bfloat16``/``float16`` dot operands otherwise. ``float32`` ``Q`` or ``K``
    uses IEEE ``float32`` ``Q @ K^T`` in both prefix and draft stages. Stage 2
    cross-split prefix reduction accumulates normalized outputs in IEEE-754
    ``float32`` using ``float32`` split weights ``l_sp / l_new`` (with
    power-of-two factorization to avoid premature weight underflow for normal
    ``exp2(m_i - m_tot)``), and the final Stage 2 prefix + draft + sink convex
    merge performs mass normalization, ``v_scale`` scaling, and output
    combination in ``float64`` before narrowing to ``float32``; thus interior
    normal ``float32`` outputs under ``v_scale`` neither overflow prematurely
    nor fail on prefix/draft cancellation, while outputs right at the
    ``FLT_MAX`` boundary carry standard ``float32`` cross-split rounding (exact
    non-overflowing saturation at ``FLT_MAX`` under upward-rounded ``float32``
    split weights amplified by deferred ``v_scale`` is not guaranteed).
- FP8 E4M3FN KV pools decode raw ``uint8`` views via ``e4m3_from_byte`` on
  ``< SM89`` GPUs where Triton does not support ``tl.float8e4nv`` pointers
  (preserving 1-byte HBM KV traffic).
- Fallback materialization (when delegating to ``fallback_extend_fwd``):
  - Unsupported FP8 KV operands with scalar scales and same-or-narrower output
    exponent range materialize to ``q_extend.dtype`` (pre-SM89 FP8, NVIDIA
    ``float8_e4m3fnuz``, FP8 with ``head_dim < 32``).
  - Whenever folding CUDA-tensor ``k_scale``/``v_scale``, or when ``o_extend``
    has wider exponent range than ``q_extend`` (``float32`` O with
    ``float16``/``bfloat16`` Q, or ``bfloat16`` O with ``float16`` Q), ALL
    fallback ``Q/K/V/O`` and KV operands promote to ``float32`` on-device:
    eager CUDA ``k_scale`` passes the exact Python float directly whenever
    ``|k_scale|`` and ``|sm_scale * k_scale * LOG2E|`` lie in normal
    ``float32`` (``[1e-37, 1e37]``) without scaling ``K`` or ``Q``; CUDA-graph
    captured fallback (which cannot synchronize ``.item()`` to host) folds CUDA
    ``k_scale`` into ``K_buffer`` directly with zero shifting whenever each
    channel's finite pool maximum ``kb_scaled = max(|K_buf|) * |k_scale|``
    already fits within finite ``float32`` (and never shifts downward unless
    ``|k_scale| < 1`` pushes ``kb_scaled`` below normal ``float32``); only when
    captured ``kb_scaled`` exceeds ``float32`` max (or underflows below normal
    ``float32`` under ``|k_scale| < 1``) does per-channel balancing derive its
    minimum power-of-two ``Q``/``K_draft`` shift strictly from ``kb_scaled``
    (preserving the dominant ``float32`` dynamic range of each channel without
    scanning minimum nonzero entries across the KV pool), assuming active/pool
    ``K_prefix``, ``K_draft``, and ``Q`` within shifted channels share normal
    ``float32`` dynamic range and the dequantized raw dot
    ``Q @ (K_prefix * k_scale)`` remains finite in ``float32`` (tiny active
    keys when ``|k_scale| < 1`` and a much larger unused pool entry shares the
    channel are outside captured max-based balancing; eager CUDA ``k_scale``
    passes the exact float directly without scaling ``K``); CUDA ``v_scale``
    delegates unscaled prefix (``V_buffer``) and unscaled draft (``V_extend``)
    passes separately and merges
    ``O_prefix.to(float64) * v_scale.to(float64) + O_draft.to(float64)`` in
    ``float64`` (requiring only the same normal ``float32`` unscaled
    weighted-sum domain as the fast path, with zero pool-value coupling and
    zero draft shifting); and copy-back updates only active ``qo_indptr`` rows
    so untouched padded rows in ``o_extend`` are preserved bit-for-bit.
- Rejects (falling back cleanly to ``fallback_extend_fwd``, expanding uniform
  compact ``QLEN_ONLY`` / ``QLEN_ONLY_BITPACKING`` masks to ``FULL_MASK``
  on-device before delegation; compact ragged calls with explicit nonuniform
  ``extend_seq_lens_cpu`` raise ``ValueError``) ``page_size != 1``,
  ``score_mod``, ``aux_tensors``, ``lse_extend``, ``block_boundaries``,
  ``logit_cap > 0``, ``sliding_window_size != -1``, ``xai_temperature_len > 0``,
  ``skip_prefix``/``skip_extend``, ``skip_prefix_custom_mask=False`` with
  ``custom_mask``, ``q_head_dim != v_head_dim``, and non-compact ragged batches.
- Synchronization, non-overlap, and CUDA-graph contract:
  - CUDA-graph capture performs zero host synchronizations (rejecting expanded
    compact fallback upper bounds above ``INT32_MAX`` on CPU); callers
    guarantee monotonic non-decreasing ``qo_indptr`` (disjoint per-request
    output row intervals) during capture.
  - Eager ``bs > 1`` eligibility verifies monotonic non-decreasing ``qo_indptr``
    on GPU so two requests can never write to the same output row; ``bs == 1``
    ``FULL_MASK``/causal eligibility performs zero host synchronizations.
  - Eager compact-mask eligibility without ``extend_seq_lens_cpu`` checks
    uniform ``qo_indptr`` on GPU and synchronizes the boolean result to the host
    via ``.item()``.
  - Independently of ``extend_seq_lens_cpu``, eager compact fallback whose CPU
    upper bound ``l_ext * (cap_prefix_tokens + bs * l_ext)`` exceeds 64 Mi cells
    synchronizes the exact total cell count via ``.item()`` (to avoid
    over-allocation and enforce ``<= INT32_MAX``).
  - Uses a fixed split grid with dynamic per-sequence ``active_splits``,
    device-side bounds guards on ``qo_indptr`` / ``kv_indices`` / KV pool /
    ``custom_mask``, graph-owned partial ``(out, m, l)`` scratch during capture,
    and stream-scoped eager scratch keyed by normalized device index and CUDA
    stream pointer.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)
from sglang.kernels.ops.speculative.bispec_tree_walk import (
    _tensors_overlap,
    normalize_qlen_bitpacked_mask,
    resolve_tree_mask_mode,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode

_MAX_SPLITS = 16
_DEFAULT_MIN_WORKSPACE_ROWS = 2048  # Covers BS<=8, W<=64 with splits without resize.
_DEFAULT_WORKSPACE_FLOOR_BYTES = 40 * 1024 * 1024  # Cap eager floor for huge h_q.
_INT32_MAX = (1 << 31) - 1
_EAGER_SYNC_FREE_CELL_LIMIT = 64 * 1024 * 1024
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)
_SUPPORTED_Q_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_STD_KV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_supported_kv_dtype(dtype: torch.dtype) -> bool:
    """Explicit whitelist of KV pool dtypes supported by the split-KV Triton kernel."""
    if dtype in _SUPPORTED_STD_KV_DTYPES:
        return True
    if dtype == torch.float8_e4m3fn:
        return True
    if dtype == torch.float8_e5m2:
        return not fp8_loads_from_bytes()
    if dtype == torch.float8_e4m3fnuz:
        return (torch.version.hip is not None) and (not fp8_loads_from_bytes())
    return False


def _has_non_overlapping_3d_layout(t: torch.Tensor) -> bool:
    """Return True iff 3D tensor ``[d0, d1, d2]`` with ``stride(2)==1`` has disjoint rows.

    Uses an exact O(log(min(s0, s1))) continued-fraction/Euclidean minimum
    distance check on the 2D outer index lattice ``{(i, j) : 0 <= i < d0, 0 <= j < d1}``
    so every valid interleaved non-overlapping layout (e.g. shape ``(3, 2, 16)``
    with strides ``(32, 48, 1)``) is accepted while every overlapping layout is
    rejected.
    """
    d0, d1, d2 = t.shape
    s0, s1, s2 = t.stride()
    if s2 != 1 or s0 < 0 or s1 < 0:
        return False
    if d2 == 0 or (d0 <= 1 and d1 <= 1):
        return True
    if d0 <= 1:
        return s1 >= d2
    if d1 <= 1:
        return s0 >= d2
    if s0 < d2 or s1 < d2:
        return False

    if s0 <= s1:
        s_lo, m_lo = s0, d0 - 1
        s_hi, m_hi = s1, d1 - 1
    else:
        s_lo, m_lo = s1, d1 - 1
        s_hi, m_hi = s0, d0 - 1

    span_lo = m_lo * s_lo + d2
    if s_hi >= span_lo:
        return True
    b_max = min(m_hi, (span_lo - 1) // s_hi)
    if b_max <= 0:
        return True

    # Two distinct lattice points overlap iff some 1 <= b <= b_max satisfies
    # min((b * s_hi) % s_lo, s_lo - (b * s_hi) % s_lo) < d2. By Lagrange's
    # theorem on best rational approximations, the minimum over 1 <= b <= b_max
    # is achieved at a convergent or semiconvergent denominator of a / s_lo.
    a = s_hi % s_lo
    if a == 0:
        return False
    if 2 * a > s_lo:
        a = s_lo - a

    r_prev, r_cur = s_lo, a
    q_prev, q_cur = 0, 1
    while True:
        if r_cur < d2:
            return False
        if r_cur == 0:
            return True
        c = r_prev // r_cur
        q_next = q_prev + c * q_cur
        if q_next <= b_max:
            r_prev, r_cur = r_cur, r_prev - c * r_cur
            q_prev, q_cur = q_cur, q_next
        else:
            m = (b_max - q_prev) // q_cur
            if m > 0 and (r_prev - m * r_cur) < d2:
                return False
            return True


def _as_contig_1d(t: torch.Tensor) -> torch.Tensor:
    flat = t.reshape(-1)
    return flat if flat.is_contiguous() else flat.contiguous()


def _as_contig_opt_1d(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    return _as_contig_1d(t)


def _normalize_device(device: str | torch.device) -> tuple[torch.device, int]:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return dev, -1
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.device("cuda", idx), int(idx)


def _normalize_packed_bitmask(
    custom_mask: torch.Tensor, bs: int, width: int
) -> torch.Tensor | None:
    """Normalize ``QLEN_ONLY_BITPACKING`` storage via the shared raw-byte contract."""
    try:
        return normalize_qlen_bitpacked_mask(custom_mask, bs, width)
    except ValueError:
        return None


@triton.jit
def _active_splits(seqlen, num_splits, BLOCK_N: tl.constexpr):
    """Per-sequence active split count (always >= 1; floor partitioning stays balanced)."""
    return tl.maximum(1, tl.minimum(num_splits, tl.cdiv(seqlen, BLOCK_N)))


@triton.jit(
    do_not_specialize=(
        "n_q_tiles",
        "max_len_extend",
        "total_q",
        "kv_bound",
        "kv_pool_max",
        "stride_lb",
        "stride_lh",
        "stride_ls",
    )
)
def _bispec_tree_verify_prefix_stage1_kernel(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    k_scale_val,
    k_scale_ptr,
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_M,
    Att_L,
    num_splits,
    n_q_tiles,
    max_len_extend,
    total_q,
    kv_bound,
    kv_pool_max,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    KV_GROUP_NUM: tl.constexpr,
    HEAD_BLOCKS_PER_KV: tl.constexpr,
    G_TILE: tl.constexpr,
    Q_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDENTITY_KV_INDICES: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    USE_BF16_QK: tl.constexpr,
    USE_FP32_QK: tl.constexpr,
    USE_BF16_PV: tl.constexpr,
    USE_FP32_PV: tl.constexpr,
    DECODE_FP8_BYTES: tl.constexpr,
):
    """Stage 1: GQA grouped-head Tensor-Core split-KV over unmasked prefix."""
    pid_bq = tl.program_id(0)
    head_block = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_batch = pid_bq // n_q_tiles
    q_tile_id = pid_bq % n_q_tiles

    cur_kv_start = tl.load(kv_indptr + cur_batch).to(tl.int64)
    cur_kv_end = tl.load(kv_indptr + cur_batch + 1).to(tl.int64)
    valid_kv_start = tl.minimum(tl.maximum(cur_kv_start, 0), kv_bound)
    valid_kv_end = tl.minimum(tl.maximum(cur_kv_end, valid_kv_start), kv_bound)
    cur_prefix_len = tl.minimum(valid_kv_end - valid_kv_start, 0x7FFFFFFF).to(tl.int32)
    active = _active_splits(cur_prefix_len, num_splits, BLOCK_N)
    if split_kv_id >= active:
        return

    cur_q_start = tl.load(qo_indptr + cur_batch).to(tl.int64)
    cur_q_end = tl.load(qo_indptr + cur_batch + 1).to(tl.int64)
    l_ext = tl.minimum(tl.maximum(cur_q_end - cur_q_start, 0), max_len_extend).to(
        tl.int32
    )
    q_start = q_tile_id * Q_TILE
    if q_start >= l_ext:
        return

    # Express 0 <= cur_q_start + offs_q < total_q as pure int32 scalar bounds on
    # offs_q so no int64 q_pos vector stays live across the KV loop.
    eff_q_start = tl.minimum(tl.maximum(-cur_q_start, 0), l_ext).to(tl.int32)
    eff_q_end = tl.minimum(tl.maximum(total_q - cur_q_start, 0), l_ext).to(tl.int32)

    kv_head = head_block // HEAD_BLOCKS_PER_KV
    g_block = head_block % HEAD_BLOCKS_PER_KV
    offs_g = g_block * G_TILE + tl.arange(0, G_TILE)
    g_mask = offs_g < KV_GROUP_NUM
    offs_h = kv_head * KV_GROUP_NUM + offs_g

    offs_q = q_start + tl.arange(0, Q_TILE)
    q_mask = (offs_q >= eff_q_start) & (offs_q < eff_q_end)

    R: tl.constexpr = G_TILE * Q_TILE
    row_mask = tl.reshape(g_mask[:, None] & q_mask[None, :], (R,))
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM

    kv_len_per_split = cur_prefix_len // active
    split_start = kv_len_per_split * split_kv_id
    split_end = tl.where(
        split_kv_id == active - 1, cur_prefix_len, split_start + kv_len_per_split
    )

    q_row_off = tl.reshape(
        (cur_q_start + offs_q[None, :].to(tl.int64)) * stride_qbs
        + offs_h[:, None].to(tl.int64) * stride_qh,
        (R,),
    )
    q = tl.load(
        Q + q_row_off[:, None] + offs_d[None, :],
        mask=row_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    k_sc = tl.load(k_scale_ptr).to(tl.float32) if K_SCALE_IS_TENSOR else k_scale_val
    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * k_sc * LOG2E

    if USE_FP32_QK:
        q_dot = q.to(tl.float32)
    elif USE_BF16_QK or DECODE_FP8_BYTES:
        q_dot = q
    else:
        q_dot = q.to(K_Buffer.dtype.element_ty)

    k_head_off = kv_head.to(tl.int64) * stride_buf_kh
    v_head_off = kv_head.to(tl.int64) * stride_buf_vh
    kv_idx_base = kv_indices + valid_kv_start

    e_max = tl.full([R], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, BLOCK_D], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    kv_zero: tl.constexpr = 0 if DECODE_FP8_BYTES else 0.0
    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + offs_n_base
        n_mask = offs_n < split_end
        if IDENTITY_KV_INDICES:
            kv_loc = valid_kv_start + offs_n.to(tl.int64)
        else:
            kv_loc_i = tl.load(kv_idx_base + offs_n, mask=n_mask, other=0)
            kv_loc = tl.minimum(tl.maximum(kv_loc_i, 0), kv_pool_max).to(tl.int64)

        k_ptrs = (
            K_Buffer + kv_loc[None, :] * stride_buf_kbs + k_head_off + offs_d[:, None]
        )
        k_raw = tl.load(k_ptrs, mask=d_mask[:, None] & n_mask[None, :], other=kv_zero)
        if USE_FP32_QK:
            k_f32 = e4m3_from_byte(k_raw) if DECODE_FP8_BYTES else k_raw.to(tl.float32)
            qk = tl.dot(q_dot, k_f32, input_precision="ieee") * qk_scale
        elif DECODE_FP8_BYTES:
            k_dot = e4m3_from_byte(k_raw).to(q_dot.dtype)
            qk = tl.dot(q_dot, k_dot) * qk_scale
        elif USE_BF16_QK:
            k_dot = k_raw.to(q_dot.dtype)
            qk = tl.dot(q_dot, k_dot) * qk_scale
        else:
            qk = tl.dot(q_dot, k_raw) * qk_scale
        qk = tl.where(n_mask[None, :], qk, -float("inf"))

        n_e_max = tl.maximum(e_max, tl.max(qk, axis=1))
        n_e_max_safe = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        re_scale = tl.math.exp2(e_max - n_e_max_safe)
        p = tl.math.exp2(qk - n_e_max_safe[:, None])

        v_ptrs = (
            V_Buffer + kv_loc[:, None] * stride_buf_vbs + v_head_off + offs_d[None, :]
        )
        v_raw = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=kv_zero)

        acc = acc * re_scale[:, None]
        if USE_FP32_PV:
            v_f32 = e4m3_from_byte(v_raw) if DECODE_FP8_BYTES else v_raw.to(tl.float32)
            acc = tl.dot(p, v_f32, acc=acc, input_precision="ieee")
        elif DECODE_FP8_BYTES:
            v_dot = e4m3_from_byte(v_raw).to(q.dtype)
            acc = tl.dot(p.to(q.dtype), v_dot, acc=acc)
        elif USE_BF16_PV:
            acc = tl.dot(p.to(q.dtype), v_raw.to(q.dtype), acc=acc)
        else:
            acc = tl.dot(p.to(v_raw.dtype), v_raw, acc=acc)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        e_max = n_e_max

    has_keys = e_sum > 0.0
    safe_sum = tl.where(has_keys, e_sum, 1.0)
    # Defer v_scale to Stage 2 final FP64 convex merge so large values * v_scale
    # never overflow before softmax weighting.
    out = tl.where(has_keys[:, None], acc / safe_sum[:, None], 0.0)
    m_out = tl.where(has_keys, e_max, -float("inf"))
    l_out = tl.where(has_keys, e_sum, 0.0)

    o_row_idx = tl.reshape(
        cur_batch.to(tl.int64) * stride_ob
        + offs_h[:, None].to(tl.int64) * stride_oh
        + split_kv_id.to(tl.int64) * stride_os
        + offs_q[None, :].to(tl.int64) * stride_ol,
        (R,),
    )
    lse_row_idx = tl.reshape(
        cur_batch.to(tl.int64) * stride_lb
        + offs_h[:, None].to(tl.int64) * stride_lh
        + split_kv_id.to(tl.int64) * stride_ls
        + offs_q[None, :].to(tl.int64),
        (R,),
    )
    tl.store(
        Att_Out + o_row_idx[:, None] + offs_d[None, :],
        out,
        mask=row_mask[:, None] & d_mask[None, :],
    )
    tl.store(Att_M + lse_row_idx, m_out, mask=row_mask)
    tl.store(Att_L + lse_row_idx, l_out, mask=row_mask)


@triton.jit(
    do_not_specialize=(
        "n_q_tiles",
        "max_len_extend",
        "total_q",
        "kv_bound",
        "custom_mask_numel",
        "stride_lb",
        "stride_lh",
        "stride_ls",
    )
)
def _bispec_tree_verify_combine_stage2_kernel(
    Att_Out,
    Att_M,
    Att_L,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    Custom_Mask,
    Mask_Indptr,
    Sinks,
    sm_scale,
    v_scale_val,
    v_scale_ptr,
    qo_indptr,
    kv_indptr,
    num_splits,
    n_q_tiles,
    max_len_extend,
    total_q,
    kv_bound,
    custom_mask_numel,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_keh,
    stride_vebs,
    stride_veh,
    stride_oobs,
    stride_ooh,
    H_Q: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    Q_TILE: tl.constexpr,
    BLOCK_N_DRAFT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N_PREFIX: tl.constexpr,
    COMPACT_WIDTH: tl.constexpr,
    MASK_MODE: tl.constexpr,  # 0=none, 1=FULL_MASK, 2=QLEN_ONLY, 3=BITPACKING
    IS_CAUSAL: tl.constexpr,
    HAS_SINK: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
    USE_FP32_DRAFT_PV: tl.constexpr,
):
    """Stage 2: LSE merge of active prefix splits + tree-masked draft-draft attention."""
    pid = tl.program_id(0)
    cur_head = pid % H_Q
    pid_bq = pid // H_Q

    cur_batch = pid_bq // n_q_tiles
    q_tile_id = pid_bq % n_q_tiles
    cur_kv_head = cur_head // KV_GROUP_NUM

    cur_q_start = tl.load(qo_indptr + cur_batch).to(tl.int64)
    cur_q_end = tl.load(qo_indptr + cur_batch + 1).to(tl.int64)
    l_ext = tl.minimum(tl.maximum(cur_q_end - cur_q_start, 0), max_len_extend).to(
        tl.int32
    )
    q_start = q_tile_id * Q_TILE
    if q_start >= l_ext:
        return

    cur_kv_start = tl.load(kv_indptr + cur_batch).to(tl.int64)
    cur_kv_end = tl.load(kv_indptr + cur_batch + 1).to(tl.int64)
    prefix_len = tl.minimum(tl.maximum(cur_kv_end - cur_kv_start, 0), 0x7FFFFFFF).to(
        tl.int32
    )
    valid_kv_start = tl.minimum(tl.maximum(cur_kv_start, 0), kv_bound)
    valid_kv_end = tl.minimum(tl.maximum(cur_kv_end, valid_kv_start), kv_bound)
    eff_prefix_len = tl.minimum(valid_kv_end - valid_kv_start, 0x7FFFFFFF).to(tl.int32)
    active = _active_splits(eff_prefix_len, num_splits, BLOCK_N_PREFIX)

    eff_q_start = tl.minimum(tl.maximum(-cur_q_start, 0), l_ext).to(tl.int32)
    eff_q_end = tl.minimum(tl.maximum(total_q - cur_q_start, 0), l_ext).to(tl.int32)
    offs_q = q_start + tl.arange(0, Q_TILE)
    mask_q = (offs_q >= eff_q_start) & (offs_q < eff_q_end)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM

    # (a) Combine active prefix splits keeping o_p NORMALIZED via factored convex
    # weights in [0, 1]: tiny masses (< 2^-64) split w = (l_sc * 2^64) * (2^-64 / l_new)
    # in pure FP32 so neither large values overflow nor small split weights underflow
    # without materializing FP64 [Q_TILE, BLOCK_D] tiles inside the split loop.
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_UP_64: tl.constexpr = 18446744073709551616.0  # 2^64
    SCALE_DN_64: tl.constexpr = 5.4210108624275222e-20  # 2^-64
    m_p = tl.full([Q_TILE], -float("inf"), dtype=tl.float32)
    l_p = tl.zeros([Q_TILE], dtype=tl.float32)
    o_p = tl.zeros([Q_TILE, BLOCK_D], dtype=tl.float32)

    if eff_prefix_len > 0:
        lse_base = (
            cur_batch.to(tl.int64) * stride_lb
            + cur_head.to(tl.int64) * stride_lh
            + offs_q.to(tl.int64)
        )
        out_base = (
            cur_batch.to(tl.int64) * stride_ob
            + cur_head.to(tl.int64) * stride_oh
            + offs_q[:, None].to(tl.int64) * stride_ol
            + offs_d[None, :]
        )
        for s in range(active):
            m_s = tl.load(
                Att_M + lse_base + s.to(tl.int64) * stride_ls,
                mask=mask_q,
                other=-float("inf"),
            )
            l_s = tl.load(
                Att_L + lse_base + s.to(tl.int64) * stride_ls,
                mask=mask_q,
                other=0.0,
            )
            o_s = tl.load(
                Att_Out + out_base + s.to(tl.int64) * stride_os,
                mask=mask_q[:, None] & mask_d[None, :],
                other=0.0,
            )
            new_m = tl.maximum(m_p, m_s)
            new_m_safe = tl.where(new_m == -float("inf"), 0.0, new_m)
            l_p_sc = tl.where(l_p > 0.0, l_p * tl.math.exp2(m_p - new_m_safe), 0.0)
            l_s_sc = tl.where(l_s > 0.0, l_s * tl.math.exp2(m_s - new_m_safe), 0.0)
            l_new = l_p_sc + l_s_sc
            safe_l_new = tl.where(l_new > 0.0, l_new, 1.0)
            tiny_p = (l_p_sc > 0.0) & (l_p_sc < SCALE_DN_64)
            tiny_s = (l_s_sc > 0.0) & (l_s_sc < SCALE_DN_64)
            if tl.max((tiny_p | tiny_s).to(tl.int32), axis=0) != 0:
                tiny_inv = SCALE_DN_64 / safe_l_new
                a_p = tl.where(tiny_p, l_p_sc * SCALE_UP_64, l_p_sc / safe_l_new)
                b_p = tl.where(tiny_p, tiny_inv, 1.0)
                a_s = tl.where(tiny_s, l_s_sc * SCALE_UP_64, l_s_sc / safe_l_new)
                b_s = tl.where(tiny_s, tiny_inv, 1.0)
                o_p = (o_p * a_p[:, None]) * b_p[:, None] + (o_s * a_s[:, None]) * b_s[
                    :, None
                ]
            else:
                w_p = l_p_sc / safe_l_new
                w_s = l_s_sc / safe_l_new
                o_p = o_p * w_p[:, None] + o_s * w_s[:, None]
            l_p = l_new
            m_p = new_m

    # (b) Draft-draft tree-masked Tensor-Core attention (base-2 logits).
    q = tl.load(
        Q
        + (cur_q_start + offs_q[:, None].to(tl.int64)) * stride_qbs
        + cur_head.to(tl.int64) * stride_qh
        + offs_d[None, :],
        mask=mask_q[:, None] & mask_d[None, :],
        other=0.0,
    )
    qk_scale = sm_scale * LOG2E

    if MASK_MODE == 1:
        mask_base = tl.load(Mask_Indptr + cur_batch).to(tl.int64)
        row_stride = prefix_len.to(tl.int64) + l_ext.to(tl.int64)
    elif MASK_MODE == 2:
        mask_base = cur_batch.to(tl.int64) * (COMPACT_WIDTH * COMPACT_WIDTH)
        row_stride = COMPACT_WIDTH
    elif MASK_MODE == 3:
        mask_base = cur_batch.to(tl.int64) * COMPACT_WIDTH
        packed_off = mask_base + offs_q.to(tl.int64)
        packed_valid = mask_q & (packed_off >= 0) & (packed_off < custom_mask_numel)
        packed_mask = tl.load(Custom_Mask + packed_off, mask=packed_valid, other=0).to(
            tl.int64
        )

    m_d = tl.full([Q_TILE], -float("inf"), dtype=tl.float32)
    l_d = tl.zeros([Q_TILE], dtype=tl.float32)
    acc_d = tl.zeros([Q_TILE, BLOCK_D], dtype=tl.float32)

    ke_head_off = cur_kv_head.to(tl.int64) * stride_keh
    ve_head_off = cur_kv_head.to(tl.int64) * stride_veh
    offs_k_base = tl.arange(0, BLOCK_N_DRAFT)

    k_limit = (
        tl.minimum(l_ext, q_start + Q_TILE) if (MASK_MODE == 0 and IS_CAUSAL) else l_ext
    )
    eff_k_end = tl.minimum(k_limit, eff_q_end)
    for k0 in range(0, eff_k_end, BLOCK_N_DRAFT):
        offs_k = k0 + offs_k_base
        mask_k = (offs_k >= eff_q_start) & (offs_k < eff_k_end)
        both = mask_q[:, None] & mask_k[None, :]
        if MASK_MODE == 0:
            if IS_CAUSAL:
                vis = both & (offs_q[:, None] >= offs_k[None, :])
            else:
                vis = both
        elif MASK_MODE == 1:
            m_off = (
                mask_base
                + offs_q[:, None].to(tl.int64) * row_stride
                + prefix_len.to(tl.int64)
                + offs_k[None, :].to(tl.int64)
            )
            m_valid = both & (m_off >= 0) & (m_off < custom_mask_numel)
            cm = tl.load(Custom_Mask + m_off, mask=m_valid, other=0)
            vis = m_valid & (cm != 0)
        elif MASK_MODE == 2:
            m_off = (
                mask_base
                + offs_q[:, None].to(tl.int64) * row_stride
                + offs_k[None, :].to(tl.int64)
            )
            m_valid = both & (m_off >= 0) & (m_off < custom_mask_numel)
            cm = tl.load(Custom_Mask + m_off, mask=m_valid, other=0)
            vis = m_valid & (cm != 0)
        else:
            vis = both & (
                ((packed_mask[:, None] >> offs_k[None, :].to(tl.int64)) & 1) != 0
            )

        ke = tl.load(
            K_Extend
            + (cur_q_start + offs_k[None, :].to(tl.int64)) * stride_kebs
            + ke_head_off
            + offs_d[:, None],
            mask=mask_d[:, None] & mask_k[None, :],
            other=0.0,
        )
        if q.dtype == tl.float32:
            qk = tl.dot(q, ke, input_precision="ieee", out_dtype=tl.float32) * qk_scale
        else:
            qk = tl.dot(q, ke, out_dtype=tl.float32) * qk_scale
        qk = tl.where(vis, qk, -float("inf"))

        row_max = tl.max(qk, axis=1)
        new_m = tl.maximum(m_d, row_max)
        new_m_safe = tl.where(new_m == -float("inf"), 0.0, new_m)
        re_scale = tl.math.exp2(m_d - new_m_safe)
        pd = tl.math.exp2(qk - new_m_safe[:, None])

        ve = tl.load(
            V_Extend
            + (cur_q_start + offs_k[:, None].to(tl.int64)) * stride_vebs
            + ve_head_off
            + offs_d[None, :],
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc_d = acc_d * re_scale[:, None]
        if USE_FP32_DRAFT_PV:
            acc_d = tl.dot(pd, ve.to(tl.float32), acc=acc_d, input_precision="ieee")
        else:
            acc_d = tl.dot(pd.to(ve.dtype), ve, acc=acc_d)
        l_d = l_d * re_scale + tl.sum(pd, axis=1)
        m_d = new_m

    has_d = l_d > 0.0
    safe_ld = tl.where(has_d, l_d, 1.0)
    o_d = tl.where(has_d[:, None], acc_d / safe_ld[:, None], 0.0)

    # (c) Merge normalized prefix (o_p, m_p, l_p) + draft (o_d, m_d, l_d) + optional sink
    # via float64 mass normalization: 1 Newton-Raphson step refines the FP32 reciprocal
    # of safe_denom_f64 to 48-bit FP64 with safe_denom_f64 * inv_denom_f64 = 1 - e^2 <= 1
    # (zero FP64 div, zero weight underflow, and zero FLT_MAX convex-sum overflow).
    m_all = tl.maximum(m_p, m_d)
    if HAS_SINK:
        sink_log2 = tl.load(Sinks + cur_head).to(tl.float32) * LOG2E
        m_all = tl.maximum(m_all, sink_log2)
    m_all_safe = tl.where(m_all == -float("inf"), 0.0, m_all)
    l_p_f64 = tl.where(l_p > 0.0, l_p * tl.math.exp2(m_p - m_all_safe), 0.0).to(
        tl.float64
    )
    l_d_f64 = tl.where(l_d > 0.0, l_d * tl.math.exp2(m_d - m_all_safe), 0.0).to(
        tl.float64
    )
    denom_f64 = l_p_f64 + l_d_f64
    if HAS_SINK:
        denom_f64 += tl.math.exp2(sink_log2 - m_all_safe).to(tl.float64)
    has_any = denom_f64 > 0.0
    safe_denom_f64 = tl.where(
        has_any, denom_f64, tl.full([Q_TILE], 1.0, dtype=tl.float64)
    )
    inv_denom_f64 = (1.0 / safe_denom_f64.to(tl.float32)).to(tl.float64)
    inv_denom_f64 = inv_denom_f64 * (2.0 - safe_denom_f64 * inv_denom_f64)
    v_sc_f64 = (
        tl.load(v_scale_ptr).to(tl.float64)
        if V_SCALE_IS_TENSOR
        else tl.full((), v_scale_val, dtype=tl.float64)
    )
    wp_f64 = (l_p_f64 * inv_denom_f64) * v_sc_f64
    wd_f64 = l_d_f64 * inv_denom_f64
    o_final = tl.where(
        has_any[:, None],
        (
            o_p.to(tl.float64) * wp_f64[:, None] + o_d.to(tl.float64) * wd_f64[:, None]
        ).to(tl.float32),
        0.0,
    )

    tl.store(
        O_Out
        + (cur_q_start + offs_q[:, None].to(tl.int64)) * stride_oobs
        + cur_head.to(tl.int64) * stride_ooh
        + offs_d[None, :],
        o_final.to(O_Out.dtype.element_ty),
        mask=mask_q[:, None] & mask_d[None, :],
    )


def _select_stage1_config(
    bs: int, h_q: int, h_kv: int, head_dim: int, l_ext: int
) -> tuple[int, int, int, int, int, int]:
    """Select (g_tile, head_blocks_per_kv, q_tile, block_n, num_splits, num_warps)."""
    kv_group = h_q // h_kv
    g_tile = min(8, triton.next_power_of_2(kv_group))
    head_blocks_per_kv = triton.cdiv(kv_group, g_tile)

    max_rows = 64 if head_dim <= 128 else 32
    min_qt = max(1, triton.cdiv(16, g_tile))
    max_qt = max(min_qt, max_rows // g_tile)
    q_tile = max(min_qt, min(max_qt, triton.next_power_of_2(max(1, l_ext))))

    r_rows = g_tile * q_tile
    if head_dim > 128:
        block_n = 32
    elif r_rows <= 32:
        block_n = 128
    else:
        block_n = 64

    n_q_tiles = triton.cdiv(l_ext, q_tile)
    n_head_blocks = h_kv * head_blocks_per_kv
    base_ctas = bs * n_q_tiles * n_head_blocks
    if base_ctas <= 8:
        num_splits = 8
    elif base_ctas <= 32:
        num_splits = 4
    elif base_ctas <= 64:
        num_splits = 2
    else:
        num_splits = 1
    num_splits = min(_MAX_SPLITS, num_splits)
    num_warps = 4
    return g_tile, head_blocks_per_kv, q_tile, block_n, num_splits, num_warps


class _TreeVerifyWorkspace:
    """Stream-scoped flat FP32 split-KV scratch for eager calls."""

    def __init__(self, device: torch.device, h_q: int, head_dim: int, cap_rows: int):
        self.device = device
        self.h_q = int(h_q)
        self.head_dim = int(head_dim)
        bytes_per_row = max(1, self.h_q * (self.head_dim + 2) * 4)
        floor_rows = min(
            _DEFAULT_MIN_WORKSPACE_ROWS,
            max(1, _DEFAULT_WORKSPACE_FLOOR_BYTES // bytes_per_row),
        )
        self._alloc(max(floor_rows, int(cap_rows)))

    def _alloc(self, cap_rows: int) -> None:
        self.cap_rows = int(cap_rows)
        self.att_out_flat = torch.empty(
            (self.cap_rows * self.h_q * self.head_dim,),
            dtype=torch.float32,
            device=self.device,
        )
        self.att_m_flat = torch.empty(
            (self.cap_rows * self.h_q,),
            dtype=torch.float32,
            device=self.device,
        )
        self.att_l_flat = torch.empty(
            (self.cap_rows * self.h_q,),
            dtype=torch.float32,
            device=self.device,
        )

    def ensure_rows(self, need_rows: int) -> None:
        if need_rows <= self.cap_rows:
            return
        self._alloc(max(need_rows, self.cap_rows * 2))

    def views(
        self, bs: int, num_splits: int, l_ext: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = bs * num_splits * l_ext
        self.ensure_rows(rows)
        att_out = self.att_out_flat[: rows * self.h_q * self.head_dim].view(
            bs, self.h_q, num_splits, l_ext, self.head_dim
        )
        att_m = self.att_m_flat[: rows * self.h_q].view(bs, self.h_q, num_splits, l_ext)
        att_l = self.att_l_flat[: rows * self.h_q].view(bs, self.h_q, num_splits, l_ext)
        return att_out, att_m, att_l


# Keyed by (device_index, cuda_stream_ptr, h_q, head_dim) for eager calls only;
# CUDA graph captures always allocate graph-owned scratch directly in the graph pool.
_WORKSPACE_CACHE: dict[tuple[int, int, int, int], _TreeVerifyWorkspace] = {}


def _get_eager_workspace(
    device: torch.device, h_q: int, head_dim: int, need_rows: int
) -> _TreeVerifyWorkspace:
    norm_dev, dev_idx = _normalize_device(device)
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (dev_idx, stream_ptr, int(h_q), int(head_dim))
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        ws = _TreeVerifyWorkspace(norm_dev, h_q, head_dim, need_rows)
        _WORKSPACE_CACHE[key] = ws
    else:
        ws.ensure_rows(need_rows)
    return ws


def _resolve_mask_mode(
    custom_mask: torch.Tensor | None,
    mask_indptr: torch.Tensor | None,
    mask_mode: TreeMaskMode | int | None,
    bs: int,
    l_ext: int,
) -> int:
    if custom_mask is None:
        return 0
    mode = resolve_tree_mask_mode(
        custom_mask,
        bs,
        l_ext,
        tree_mask_mode=mask_mode,
        mask_indptr=mask_indptr,
    )
    if mode == TreeMaskMode.FULL_MASK:
        return 1
    if mode == TreeMaskMode.QLEN_ONLY:
        return 2
    return 3


@triton.jit
def _scatter_compact_tree_mask_kernel(
    tree_ptr,
    full_mask_ptr,
    mask_indptr_i64_ptr,
    prefix_lens_i64_ptr,
    q_lens_i64_ptr,
    bs,
    max_cells,
    COMPACT_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Copy ``[bs, W, W]`` compact draft masks into ``FULL_MASK`` using pre-validated int64 lengths."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    if b >= bs:
        return
    q_len = tl.load(q_lens_i64_ptr + b)
    q_len_i32 = tl.minimum(tl.maximum(q_len, 0), COMPACT_WIDTH).to(tl.int32)
    if r >= q_len_i32:
        return
    prefix_len = tl.maximum(tl.load(prefix_lens_i64_ptr + b), 0)
    mask_base = tl.load(mask_indptr_i64_ptr + b)
    row_stride = prefix_len + q_len_i32.to(tl.int64)

    offs_c = tl.arange(0, BLOCK_W)
    c_mask = (offs_c < q_len_i32) & (offs_c < COMPACT_WIDTH)
    src_off = (
        b.to(tl.int64) * (COMPACT_WIDTH * COMPACT_WIDTH)
        + r.to(tl.int64) * COMPACT_WIDTH
        + offs_c.to(tl.int64)
    )
    vals = tl.load(tree_ptr + src_off, mask=c_mask, other=0)
    dst_off = mask_base + r.to(tl.int64) * row_stride + prefix_len + offs_c.to(tl.int64)
    tl.store(
        full_mask_ptr + dst_off,
        vals,
        mask=c_mask & (dst_off >= 0) & (dst_off < max_cells),
    )


def _expand_compact_mask_to_full_mask(
    custom_mask: torch.Tensor,
    kv_indptr: torch.Tensor,
    qo_indptr: torch.Tensor,
    max_len_extend: int,
    mask_mode: TreeMaskMode,
    *,
    cap_prefix_tokens: int,
    extend_seq_lens_cpu: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand a compact ``QLEN_ONLY`` / ``QLEN_ONLY_BITPACKING`` mask into ``FULL_MASK`` on-device.

    CUDA-graph capture safe and sync-free whenever the CPU upper bound
    ``l_ext * (cap_prefix_tokens + bs * l_ext)`` is within 64 Mi cells. Eager
    calls whose upper bound exceeds 64 Mi cells query the exact total cell count
    on-device to avoid over-allocation; any expanded mask exceeding ``INT32_MAX``
    offsets is rejected explicitly with ``ValueError`` before ``int32`` cast.
    Callers with ``sliding_window_size > 0`` must pair this mask with zeroed
    ``window_kv_offsets`` so ``extend_attention_fwd`` indexes the shortened
    ``prefix_len + q_len`` rows cleanly.
    """
    if qo_indptr.ndim != 1 or qo_indptr.shape[0] < 1:
        raise ValueError(
            f"qo_indptr must be 1D with length >= 1, got shape {tuple(qo_indptr.shape)}"
        )
    qo_c = _as_contig_1d(qo_indptr)
    bs = int(qo_c.shape[0] - 1)
    if kv_indptr.ndim != 1 or kv_indptr.shape[0] < bs + 1:
        raise ValueError(
            f"kv_indptr must be 1D with length >= {bs + 1}, got shape {tuple(kv_indptr.shape)}"
        )
    kv_c = _as_contig_1d(kv_indptr)
    l_ext = int(max_len_extend)
    dev = custom_mask.device
    if extend_seq_lens_cpu is not None:
        if len(extend_seq_lens_cpu) != bs or any(
            int(x) != l_ext for x in extend_seq_lens_cpu
        ):
            raise ValueError(
                f"Cannot expand compact {mask_mode.name} mask for ragged extend batch "
                f"(max_len_extend={l_ext}, extend_seq_lens_cpu={list(extend_seq_lens_cpu)})"
            )

    if mask_mode == TreeMaskMode.QLEN_ONLY:
        need = bs * l_ext * l_ext
        flat = custom_mask.reshape(-1)
        if flat.numel() < need:
            raise ValueError(
                f"QLEN_ONLY custom_mask numel={flat.numel()} < bs*W*W={need}"
            )
        tree_3d = flat[:need].contiguous().view(bs, l_ext, l_ext).to(torch.bool)
    elif mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_words = _normalize_packed_bitmask(custom_mask, bs, l_ext)
        if packed_words is None:
            raise ValueError(
                f"Incompatible QLEN_ONLY_BITPACKING custom_mask for bs={bs}, width={l_ext}, "
                f"dtype={custom_mask.dtype}, numel={custom_mask.numel()}"
            )
        shifts = torch.arange(l_ext, device=dev, dtype=torch.int64)
        tree_3d = (
            (
                (
                    packed_words.view(bs, l_ext).to(torch.int64)[:, :, None]
                    >> shifts[None, None, :]
                )
                & 1
            )
            .to(torch.bool)
            .contiguous()
        )
    else:
        raise ValueError(f"Expected compact mask mode, got {mask_mode}")

    q_s = qo_c[:bs].to(device=dev, dtype=torch.int64)
    q_e = qo_c[1 : bs + 1].to(device=dev, dtype=torch.int64)
    q_same_sign = (q_s >= 0) == (q_e >= 0)
    q_cross_sat = (~q_same_sign) & ((q_e >= l_ext) | (q_s <= (q_e - l_ext)))
    q_diff_safe = torch.where(
        q_e <= q_s,
        torch.zeros_like(q_s),
        torch.where(q_cross_sat, torch.full_like(q_s, l_ext), q_e - q_s),
    )
    q_lens = q_diff_safe.clamp(0, l_ext)

    cap_pref = max(0, int(cap_prefix_tokens))
    # Saturate each request's individual prefix length to [0, cap_pref] using
    # overflow-free int64 subtraction BEFORE cumsum (preventing signed int64
    # wrap on extreme endpoints such as [0, INT64_MAX, 0, INT64_MAX-1, INT64_MAX]).
    # Also cap per-request length to <= (2^62 // max(bs, 1)) so cumsum itself can
    # never overflow int64 even for adversarial huge cap_pref.
    kv_s = kv_c[:bs].to(device=dev, dtype=torch.int64)
    kv_e = kv_c[1 : bs + 1].to(device=dev, dtype=torch.int64)
    max_single = min(cap_pref, (1 << 62) // max(bs, 1))
    kv_same_sign = (kv_s >= 0) == (kv_e >= 0)
    kv_cross_sat = (~kv_same_sign) & (
        (kv_e >= max_single) | (kv_s <= (kv_e - max_single))
    )
    raw_prefix_lens = torch.where(
        kv_e <= kv_s,
        torch.zeros_like(kv_s),
        torch.where(kv_cross_sat, torch.full_like(kv_s, max_single), kv_e - kv_s),
    ).clamp(0, max_single)
    cum_pref = raw_prefix_lens.cumsum(0)
    prev_pref = cum_pref - raw_prefix_lens
    prefix_lens = (
        cum_pref.clamp_max(cap_pref) - prev_pref.clamp_max(cap_pref)
    ).clamp_min(0)
    row_strides = prefix_lens + q_lens
    seg_lens = row_strides * q_lens
    mask_indptr_i64 = torch.zeros((bs + 1,), dtype=torch.int64, device=dev)
    mask_indptr_i64[1:] = seg_lens.cumsum(0)

    capturing = torch.cuda.is_current_stream_capturing()
    cap_total_cells = l_ext * (cap_pref + bs * l_ext)
    if capturing:
        if cap_total_cells > _INT32_MAX:
            raise ValueError(
                f"Expanded FULL_MASK upper bound ({cap_total_cells} cells) exceeds "
                f"INT32_MAX ({_INT32_MAX}) during CUDA graph capture."
            )
        alloc_cells = cap_total_cells
    elif cap_total_cells > _EAGER_SYNC_FREE_CELL_LIMIT:
        exact_cells = int(mask_indptr_i64[-1].item())
        if exact_cells > _INT32_MAX:
            raise ValueError(
                f"Expanded FULL_MASK requires {exact_cells} cells, exceeding "
                f"INT32_MAX ({_INT32_MAX}) for int32 mask_indptr."
            )
        alloc_cells = exact_cells
    else:
        alloc_cells = cap_total_cells

    mask_indptr = mask_indptr_i64.to(torch.int32)
    full_mask = torch.ones((alloc_cells,), dtype=torch.bool, device=dev)
    if bs == 0 or l_ext == 0 or alloc_cells == 0:
        return full_mask, mask_indptr

    block_w = max(16, triton.next_power_of_2(l_ext))
    _scatter_compact_tree_mask_kernel[(bs, l_ext)](
        tree_3d.view(torch.uint8),
        full_mask.view(torch.uint8),
        mask_indptr_i64,
        prefix_lens,
        q_lens,
        bs,
        alloc_cells,
        COMPACT_WIDTH=l_ext,
        BLOCK_W=block_w,
        num_warps=1,
    )
    return full_mask, mask_indptr


def _sanitize_captured_kv_indptr(
    kv_indptr: torch.Tensor,
    bs: int,
    cap_prefix: int,
) -> torch.Tensor:
    """Construct consistent monotonic capped ``eff_kv`` on-device (zero host syncs)."""
    kv_i64 = _as_contig_1d(kv_indptr)[: bs + 1].to(torch.int64)
    cap_p = max(0, int(cap_prefix))
    base0 = kv_i64[0].clamp(0, cap_p)
    avail = (cap_p - base0).clamp_min(0)
    max_single = min(cap_p, (1 << 62) // max(bs, 1))
    ks, ke = kv_i64[:-1], kv_i64[1:]
    same_s = (ks >= 0) == (ke >= 0)
    cross_s = (~same_s) & ((ke >= max_single) | (ks <= (ke - max_single)))
    raw_p = torch.where(
        ke <= ks,
        torch.zeros_like(ks),
        torch.where(cross_s, torch.full_like(ks, max_single), ke - ks),
    ).clamp(0, max_single)
    cum_p = raw_p.cumsum(0)
    prev_p = cum_p - raw_p
    eff_lens = (cum_p.clamp_max(avail) - prev_p.clamp_max(avail)).clamp_min(0)
    eff_kv = torch.empty((bs + 1,), dtype=torch.int64, device=kv_i64.device)
    eff_kv[0] = base0
    eff_kv[1:] = base0 + eff_lens.cumsum(0)
    return eff_kv


def _build_active_output_row_mask(
    qo_indptr: torch.Tensor,
    total_q: int,
    max_len_extend: int,
) -> torch.Tensor:
    """Return 1D bool mask of rows in ``[0, total_q)`` covered by monotonic ``qo_indptr``."""
    bs = int(qo_indptr.shape[0] - 1)
    dev = qo_indptr.device
    if bs <= 0 or total_q <= 0 or max_len_extend <= 0:
        return torch.zeros((total_q,), dtype=torch.bool, device=dev)
    row_ids = torch.arange(total_q, device=dev, dtype=torch.int64)
    q_s = qo_indptr[:bs].to(torch.int64)
    q_e = torch.minimum(
        qo_indptr[1 : bs + 1].to(torch.int64), q_s + int(max_len_extend)
    ).clamp_min(q_s)
    idx = torch.searchsorted(q_e, row_ids, right=True)
    in_bounds = idx < bs
    safe_idx = idx.clamp_max(bs - 1)
    return in_bounds & (row_ids >= q_s[safe_idx]) & (row_ids < q_e[safe_idx])


def _finite_channel_abs_amax_f64(
    t: torch.Tensor, head_dim: int, device: torch.device
) -> torch.Tensor:
    if t.numel() == 0 or t.ndim != 3:
        return torch.zeros((1, 1, head_dim), dtype=torch.float64, device=device)
    tf = t.float()
    return (
        torch.where(torch.isfinite(tf), tf.abs(), 0.0)
        .amax(dim=(0, 1))
        .reshape(1, 1, head_dim)
        .to(torch.float64)
    )


def _materialize_kv_for_fallback(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    kv_indices: torch.Tensor | None,
    k_scale: Any,
    v_scale: Any,
    *,
    sm_scale: float | None = None,
    identity_kv_indices: bool,
    page_size: int,
    cast_fp8: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    Any,
    Any,
    torch.Tensor | None,
]:
    """Materialize KV operands and handle CUDA tensor scales safely for stock fallback.

    When CUDA-tensor ``k_scale``/``v_scale`` must be handled for stock fallback,
    promotes fallback ``Q/K/V/O`` to ``float32`` so large products (e.g. FP8
    ``448 * 256 = 114688``) cannot overflow ``float16``.
    - Eager CUDA ``k_scale`` passes the exact Python float directly whenever
      ``|k_scale|`` and ``|sm_scale * k_scale * LOG2E|`` fit in normal
      ``float32`` (avoiding operand folding); during CUDA graph capture or
      extreme ``k_scale``, uses per-channel ``[1, 1, D]`` balanced power-of-two
      ``Q``/``K`` folding.
    - CUDA ``v_scale`` passes unscaled ``src_v`` directly into the separated
      prefix fallback pass and returns ``fb_v_post = v_scale.to(float64)`` so
      prefix scaling happens purely in the FP64 merge (zero numerator overflow,
      zero pool-value coupling, and zero draft shifting).
    """
    q_dtype = q_extend.dtype
    dev = q_extend.device
    capturing = q_extend.is_cuda and torch.cuda.is_current_stream_capturing()
    k_scale_cuda = isinstance(k_scale, torch.Tensor) and k_scale.is_cuda
    v_scale_cuda = isinstance(v_scale, torch.Tensor) and v_scale.is_cuda

    k_scale_fold_on_device = k_scale_cuda
    if k_scale_cuda and not capturing:
        k_sc_host = float(k_scale.item())
        sm_eff = (
            float(sm_scale)
            if sm_scale is not None
            else 1.0 / (max(1, int(q_extend.shape[-1])) ** 0.5)
        )
        prod_k = abs(sm_eff * k_sc_host * 1.4426950408889634)
        k_abs = abs(k_sc_host)
        if k_sc_host == 0.0 or (
            math.isfinite(k_sc_host)
            and math.isfinite(prod_k)
            and (1e-37 <= k_abs <= 1e37)
            and (prod_k == 0.0 or (1e-37 <= prod_k <= 1e37))
        ):
            fb_k_scale: Any = k_sc_host
            k_scale_fold_on_device = False
        else:
            fb_k_scale = 1.0
    else:
        fb_k_scale = (
            1.0
            if k_scale_cuda
            else (
                float(k_scale.item()) if isinstance(k_scale, torch.Tensor) else k_scale
            )
        )

    fb_v_scale: Any = (
        1.0
        if v_scale_cuda
        else (float(v_scale.item()) if isinstance(v_scale, torch.Tensor) else v_scale)
    )

    wider_range_out = (
        o_extend.dtype == torch.float32 and q_dtype != torch.float32
    ) or (o_extend.dtype == torch.bfloat16 and q_dtype == torch.float16)
    fold_in_fp32 = k_scale_cuda or v_scale_cuda or wider_range_out
    work_dtype = torch.float32 if fold_in_fp32 else q_dtype

    fb_o = (
        torch.empty_like(o_extend, dtype=work_dtype)
        if o_extend.dtype != work_dtype or v_scale_cuda
        else o_extend
    )
    fb_v_ext = (
        v_extend.to(work_dtype)
        if (fold_in_fp32 or (cast_fp8 and v_extend.dtype in _FP8_DTYPES))
        else v_extend
    )

    need_k_buf = (
        fold_in_fp32
        or (cast_fp8 and k_buffer.dtype in _FP8_DTYPES)
        or k_scale_fold_on_device
    )
    need_v_buf = (
        fold_in_fp32 or (cast_fp8 and v_buffer.dtype in _FP8_DTYPES) or v_scale_cuda
    )
    if not need_k_buf and not need_v_buf:
        fb_q = q_extend.to(work_dtype) if q_extend.dtype != work_dtype else q_extend
        fb_k_ext = (
            k_extend.to(work_dtype)
            if (fold_in_fp32 or (cast_fp8 and k_extend.dtype in _FP8_DTYPES))
            else k_extend
        )
        return (
            fb_q,
            fb_k_ext,
            fb_v_ext,
            fb_o,
            k_buffer,
            v_buffer,
            kv_indices,
            fb_k_scale,
            fb_v_scale,
            None,
        )

    kv_idx_c = _as_contig_opt_1d(kv_indices)
    pool_cap = min(int(k_buffer.shape[0]), int(v_buffer.shape[0]))
    if (
        page_size == 1
        and not identity_kv_indices
        and kv_idx_c is not None
        and k_buffer.ndim == 3
        and v_buffer.ndim == 3
        and pool_cap > 0
        and kv_idx_c.shape[0] < pool_cap
    ):
        active_idx = kv_idx_c.to(torch.int64).clamp(0, pool_cap - 1)
        src_k = k_buffer.index_select(0, active_idx)
        src_v = v_buffer.index_select(0, active_idx)
        fb_kv_idx: torch.Tensor | None = torch.arange(
            active_idx.shape[0], dtype=kv_idx_c.dtype, device=kv_idx_c.device
        )
    else:
        src_k = k_buffer
        src_v = v_buffer
        fb_kv_idx = kv_idx_c

    if k_scale_fold_on_device:
        head_dim = int(q_extend.shape[-1])
        flt_max_f64 = float(torch.finfo(torch.float32).max)
        flt_min_f64 = float(torch.finfo(torch.float32).tiny)
        k_sc_f64 = k_scale.reshape(1, 1, 1).to(torch.float64)
        k_sc_abs = k_sc_f64.abs()
        kb_amax = _finite_channel_abs_amax_f64(src_k, head_dim, dev)
        q_amax = _finite_channel_abs_amax_f64(q_extend, head_dim, dev)
        ke_amax = _finite_channel_abs_amax_f64(k_extend, head_dim, dev)
        kb_scaled = kb_amax * k_sc_abs
        _, e_ks_prod = torch.frexp(kb_scaled)
        _, e_q = torch.frexp(q_amax)
        _, e_ke = torch.frexp(ke_amax)
        valid_k = torch.isfinite(k_sc_f64) & (k_sc_f64 != 0.0) & (kb_amax > 0.0)
        # Only shift upward when |K_prefix * k_scale| actually exceeds FLT_MAX.
        excess_0 = (e_ks_prod - 128).clamp_min(0)
        excess = torch.where(
            kb_scaled > flt_max_f64,
            excess_0
            + (torch.ldexp(kb_scaled, -excess_0) > flt_max_f64).to(excess_0.dtype),
            torch.zeros_like(excess_0),
        )
        # Zero Q channels have arbitrary upward power-of-two headroom (avoids 0 * inf).
        r_q0 = (128 - e_q).clamp_min(0)
        r_q_exact = (
            r_q0 - (torch.ldexp(q_amax, r_q0) > flt_max_f64).to(r_q0.dtype)
        ).clamp_min(0)
        room_q_up = torch.where(q_amax > 0.0, r_q_exact, torch.full_like(e_q, 1024))
        s_up = torch.minimum(excess, room_q_up)
        # Only shift downward when |k_scale| < 1 pushes |K_prefix * k_scale| subnormal.
        underflow_k = torch.where(
            (k_sc_abs < 1.0) & (kb_scaled > 0.0) & (kb_scaled < flt_min_f64),
            (-125 - e_ks_prod).clamp_min(0),
            torch.zeros_like(e_ks_prod),
        )
        room_q_dn = torch.where(
            q_amax > 0.0, (e_q + 125).clamp_min(0), torch.zeros_like(e_q)
        )
        r_ke0 = (128 - e_ke).clamp_min(0)
        r_ke_exact = (
            r_ke0 - (torch.ldexp(ke_amax, r_ke0) > flt_max_f64).to(r_ke0.dtype)
        ).clamp_min(0)
        room_ke_up = torch.where(ke_amax > 0.0, r_ke_exact, torch.full_like(e_ke, 1024))
        s_dn = torch.minimum(torch.minimum(underflow_k, room_q_dn), room_ke_up)
        shift_q = torch.where(
            valid_k,
            torch.where(excess > 0, s_up, -s_dn),
            torch.zeros_like(e_ks_prod),
        )
        ones_k = torch.ones_like(kb_amax)
        q_mul = torch.ldexp(ones_k, shift_q)
        k_mul = torch.ldexp(ones_k, -shift_q)
        fb_q = (q_extend.to(torch.float64) * q_mul).to(work_dtype)
        fb_k_ext = (k_extend.to(torch.float64) * k_mul).to(work_dtype)
        fb_k_buf = (src_k.to(torch.float64) * (k_sc_f64 * k_mul)).to(work_dtype)
    else:
        fb_q = q_extend.to(work_dtype) if q_extend.dtype != work_dtype else q_extend
        fb_k_ext = (
            k_extend.to(work_dtype)
            if (fold_in_fp32 or (cast_fp8 and k_extend.dtype in _FP8_DTYPES))
            else k_extend
        )
        fb_k_buf = src_k.to(work_dtype) if need_k_buf else src_k

    fb_v_post: torch.Tensor | None = (
        v_scale.reshape(1).to(torch.float64) if v_scale_cuda else None
    )
    fb_v_buf = src_v.to(work_dtype) if need_v_buf else src_v

    return (
        fb_q,
        fb_k_ext,
        fb_v_ext,
        fb_o,
        fb_k_buf,
        fb_v_buf,
        fb_kv_idx,
        fb_k_scale,
        fb_v_scale,
        fb_v_post,
    )


def can_handle_bispec_tree_verify(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask: torch.Tensor | None,
    is_causal: bool,
    mask_indptr: torch.Tensor | None,
    max_len_extend: int,
    *,
    logit_cap: float = 0.0,
    skip_prefix_custom_mask: bool = True,
    sliding_window_size: int | None = -1,
    sinks: torch.Tensor | None = None,
    xai_temperature_len: int | None = -1,
    lse_extend: torch.Tensor | None = None,
    skip_prefix: bool = False,
    skip_extend: bool = False,
    page_size: int = 1,
    score_mod: Any = None,
    aux_tensors: Any = None,
    block_boundaries: Any = None,
    extend_seq_lens_cpu: Sequence[int] | None = None,
    identity_kv_indices: bool = False,
    mask_mode: TreeMaskMode | int | None = TreeMaskMode.FULL_MASK,
    k_scale: Any = 1.0,
    v_scale: Any = 1.0,
    _qo_monotonic_verified: bool = False,
) -> bool:
    """Return True iff the GQA split-KV tree-verify kernel matches ``extend_attention_fwd``."""
    if page_size != 1:
        return False
    if score_mod is not None or aux_tensors is not None:
        return False
    if lse_extend is not None or block_boundaries is not None:
        return False
    if skip_prefix or skip_extend:
        return False
    if logit_cap is not None and float(logit_cap) > 0.0:
        return False
    if sliding_window_size is not None and int(sliding_window_size) != -1:
        return False
    if xai_temperature_len is not None and int(xai_temperature_len) > 0:
        return False
    if custom_mask is not None and not skip_prefix_custom_mask:
        return False
    if not identity_kv_indices and kv_indices is None:
        return False

    if not q_extend.is_cuda:
        return False
    dev = q_extend.device
    if (
        k_extend.device != dev
        or v_extend.device != dev
        or o_extend.device != dev
        or k_buffer.device != dev
        or v_buffer.device != dev
        or qo_indptr.device != dev
        or kv_indptr.device != dev
        or (kv_indices is not None and kv_indices.device != dev)
        or (custom_mask is not None and custom_mask.device != dev)
        or (mask_indptr is not None and mask_indptr.device != dev)
        or (sinks is not None and sinks.device != dev)
        or (
            isinstance(k_scale, torch.Tensor)
            and (
                k_scale.numel() != 1
                or (k_scale.device.type != "cpu" and k_scale.device != dev)
            )
        )
        or (
            isinstance(v_scale, torch.Tensor)
            and (
                v_scale.numel() != 1
                or (v_scale.device.type != "cpu" and v_scale.device != dev)
            )
        )
        or qo_indptr.ndim != 1
        or kv_indptr.ndim != 1
        or qo_indptr.dtype not in (torch.int32, torch.int64)
        or kv_indptr.dtype not in (torch.int32, torch.int64)
        or (
            kv_indices is not None
            and (
                kv_indices.ndim != 1
                or kv_indices.dtype not in (torch.int32, torch.int64)
            )
        )
        or (
            mask_indptr is not None
            and (
                mask_indptr.ndim != 1
                or mask_indptr.dtype not in (torch.int32, torch.int64)
            )
        )
        or q_extend.ndim != 3
        or k_extend.ndim != 3
        or v_extend.ndim != 3
        or o_extend.ndim != 3
        or k_buffer.ndim != 3
        or v_buffer.ndim != 3
    ):
        return False
    if k_buffer.shape[0] != v_buffer.shape[0]:
        return False
    if (
        q_extend.stride(-1) != 1
        or k_extend.stride(-1) != 1
        or v_extend.stride(-1) != 1
        or not _has_non_overlapping_3d_layout(o_extend)
        or k_buffer.stride(-1) != 1
        or v_buffer.stride(-1) != 1
    ):
        return False
    for src in (
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        mask_indptr,
        sinks,
        k_scale if isinstance(k_scale, torch.Tensor) and k_scale.is_cuda else None,
        v_scale if isinstance(v_scale, torch.Tensor) and v_scale.is_cuda else None,
    ):
        if src is not None and _tensors_overlap(o_extend, src):
            return False

    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0 or head_dim <= 0 or head_dim > 256:
        return False
    if (
        k_buffer.shape[1] != h_kv
        or v_buffer.shape[1] != h_kv
        or v_extend.shape[1] != h_kv
        or o_extend.shape[1] != h_q
    ):
        return False
    if (
        k_extend.shape[2] != head_dim
        or v_extend.shape[2] != head_dim
        or o_extend.shape[2] != head_dim
        or k_buffer.shape[2] != head_dim
        or v_buffer.shape[2] != head_dim
        or q_extend.dtype not in _SUPPORTED_Q_DTYPES
        or o_extend.dtype not in _SUPPORTED_Q_DTYPES
        or q_extend.dtype != k_extend.dtype
        or q_extend.dtype != v_extend.dtype
    ):
        return False
    if sinks is not None and (sinks.ndim != 1 or sinks.shape[0] != h_q):
        return False

    # Explicit KV dtype whitelist (rejects packed FP4 such as float4_e2m1fn_x2,
    # NVIDIA float8_e4m3fnuz, and < SM89 float8_e5m2).
    if not _is_supported_kv_dtype(k_buffer.dtype) or not _is_supported_kv_dtype(
        v_buffer.dtype
    ):
        return False

    # On < SM89 GPUs without native Triton FP8 pointers, byte-backed decoding
    # supports matching E4M3FN KV pools only.
    if (k_buffer.dtype in _FP8_DTYPES or v_buffer.dtype in _FP8_DTYPES) and (
        fp8_loads_from_bytes()
    ):
        if (
            k_buffer.dtype != torch.float8_e4m3fn
            or v_buffer.dtype != torch.float8_e4m3fn
        ):
            return False

    bs = qo_indptr.shape[0] - 1
    if bs < 1 or kv_indptr.shape[0] < bs + 1:
        return False
    try:
        l_ext = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    if l_ext < 1:
        return False
    if (
        q_extend.shape[0] != bs * l_ext
        or k_extend.shape[0] != bs * l_ext
        or v_extend.shape[0] != bs * l_ext
        or o_extend.shape[0] != bs * l_ext
    ):
        return False

    _, head_blocks_per_kv, _, _, _, _ = _select_stage1_config(
        bs, h_q, h_kv, head_dim, l_ext
    )
    q_tile_s2 = 16
    n_q_tiles_s2 = triton.cdiv(l_ext, q_tile_s2)
    if h_kv * head_blocks_per_kv > 65535 or bs * n_q_tiles_s2 * h_q > _INT32_MAX:
        return False

    resolved_mode = _resolve_mask_mode(custom_mask, mask_indptr, mask_mode, bs, l_ext)
    if resolved_mode == 1 and (
        mask_indptr is None
        or mask_indptr.shape[0] < bs + 1
        or custom_mask is None
        or custom_mask.dtype not in (torch.bool, torch.uint8, torch.int8)
        or custom_mask.numel() < bs * l_ext * l_ext
    ):
        return False
    if resolved_mode == 2 and custom_mask.numel() < bs * l_ext * l_ext:
        return False
    if resolved_mode == 3 and _normalize_packed_bitmask(custom_mask, bs, l_ext) is None:
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    if bs > 1 and not capturing and not _qo_monotonic_verified:
        # Reject non-monotonic qo_indptr (e.g. [0, 1, 0, 1]) eagerly so two
        # requests can never write to the same physical output row concurrently.
        if not bool(torch.all(qo_indptr[1 : bs + 1] >= qo_indptr[:bs]).item()):
            return False
    if resolved_mode in (2, 3):
        if extend_seq_lens_cpu is not None:
            if len(extend_seq_lens_cpu) != bs or any(
                int(x) != l_ext for x in extend_seq_lens_cpu
            ):
                return False
        elif not capturing:
            q_lens = qo_indptr[1 : bs + 1] - qo_indptr[:bs]
            if not bool(torch.all(q_lens == l_ext).item()):
                return False
    return True


def _unpack_kv_scale(
    scale: Any, fallback_ptr: torch.Tensor
) -> tuple[float, torch.Tensor, bool]:
    if scale is None:
        return 1.0, fallback_ptr, False
    if isinstance(scale, torch.Tensor):
        if scale.numel() == 1 and scale.is_cuda:
            return 1.0, scale, True
        return float(scale.item()), fallback_ptr, False
    return float(scale), fallback_ptr, False


def bispec_tree_verify_splitkv_fwd(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask: torch.Tensor | None,
    is_causal: bool,
    mask_indptr: torch.Tensor | None,
    max_len_extend: int,
    k_scale: Any = 1.0,
    v_scale: Any = 1.0,
    sm_scale: float | None = None,
    logit_cap: float = 0.0,
    skip_prefix_custom_mask: bool = True,
    sliding_window_size: int = -1,
    sinks: torch.Tensor | None = None,
    window_kv_offsets: torch.Tensor | None = None,
    xai_temperature_len: int = -1,
    lse_extend: torch.Tensor | None = None,
    skip_prefix: bool = False,
    skip_extend: bool = False,
    page_size: int = 1,
    score_mod: Any = None,
    aux_tensors: Any = None,
    extend_seq_lens_cpu: Any = None,
    identity_kv_indices: bool = False,
    bf16_dot: bool = False,
    block_boundaries: Any = None,
    *,
    max_bs: int | None = None,
    mask_mode: TreeMaskMode | int | None = TreeMaskMode.FULL_MASK,
    _force_fp8_byte_decode: bool = False,
    _qo_monotonic_verified: bool = False,
) -> bool:
    """Run GQA grouped-head split-KV tree-verify attention; return False to fall back."""
    if not can_handle_bispec_tree_verify(
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        is_causal,
        mask_indptr,
        max_len_extend,
        logit_cap=logit_cap,
        skip_prefix_custom_mask=skip_prefix_custom_mask,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        xai_temperature_len=xai_temperature_len,
        lse_extend=lse_extend,
        skip_prefix=skip_prefix,
        skip_extend=skip_extend,
        page_size=page_size,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        block_boundaries=block_boundaries,
        extend_seq_lens_cpu=extend_seq_lens_cpu,
        identity_kv_indices=identity_kv_indices,
        mask_mode=mask_mode,
        k_scale=k_scale,
        v_scale=v_scale,
        _qo_monotonic_verified=_qo_monotonic_verified,
    ):
        return False

    bs = qo_indptr.shape[0] - 1
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    l_ext = int(max_len_extend)
    kv_group = h_q // h_kv
    scale_f = float(sm_scale) if sm_scale is not None else 1.0 / (head_dim**0.5)

    g_tile, head_blocks_per_kv, q_tile, block_n, num_splits, num_warps = (
        _select_stage1_config(bs, h_q, h_kv, head_dim, l_ext)
    )
    n_q_tiles = triton.cdiv(l_ext, q_tile)
    n_head_blocks = h_kv * head_blocks_per_kv

    # Graph captures own dedicated partial (out, m, l) storage in the graph pool so
    # independent graphs never race; eager calls reuse stream-scoped storage.
    if torch.cuda.is_current_stream_capturing():
        att_out = torch.empty(
            (bs, h_q, num_splits, l_ext, head_dim),
            dtype=torch.float32,
            device=q_extend.device,
        )
        att_m = torch.empty(
            (bs, h_q, num_splits, l_ext),
            dtype=torch.float32,
            device=q_extend.device,
        )
        att_l = torch.empty(
            (bs, h_q, num_splits, l_ext),
            dtype=torch.float32,
            device=q_extend.device,
        )
    else:
        cap_bs = bs if max_bs is None else max(bs, min(int(max_bs), 64))
        _, _, _, _, cap_splits, _ = _select_stage1_config(
            cap_bs, h_q, h_kv, head_dim, l_ext
        )
        need_rows = max(bs * num_splits * l_ext, cap_bs * cap_splits * l_ext)
        ws = _get_eager_workspace(q_extend.device, h_q, head_dim, need_rows)
        att_out, att_m, att_l = ws.views(bs, num_splits, l_ext)

    k_scale_val, k_scale_ptr, k_scale_is_tensor = _unpack_kv_scale(k_scale, q_extend)
    v_scale_val, v_scale_ptr, v_scale_is_tensor = _unpack_kv_scale(v_scale, q_extend)

    k_is_fp8 = k_buffer.dtype in _FP8_DTYPES
    v_is_fp8 = v_buffer.dtype in _FP8_DTYPES
    is_fp8_pool = k_is_fp8 or v_is_fp8
    decode_fp8_bytes = bool(
        is_fp8_pool
        and k_buffer.dtype == torch.float8_e4m3fn
        and v_buffer.dtype == torch.float8_e4m3fn
        and (fp8_loads_from_bytes() or _force_fp8_byte_decode)
    )
    # For FP8 or mixed-precision KV pools:
    # - Select IEEE FP32 QK whenever either Q or K is FP32 (preventing TF32
    #   divergence on mixed FP32 Q + narrower K pools) or FP16 Q pairs with
    #   BF16 K. Select IEEE FP32 PV whenever Q is FP16/FP32 or V is FP32.
    # - For BF16 Q with FP8/FP16 KV, upcast K/V in registers to BF16.
    use_fp32_qk = bool(
        q_extend.dtype == torch.float32
        or k_buffer.dtype == torch.float32
        or (q_extend.dtype == torch.float16 and k_buffer.dtype == torch.bfloat16)
    )
    use_bf16_qk = bool(
        (not use_fp32_qk)
        and (
            bf16_dot
            or decode_fp8_bytes
            or k_is_fp8
            or (q_extend.dtype != k_buffer.dtype)
        )
    )
    use_fp32_pv = bool(
        q_extend.dtype in (torch.float16, torch.float32)
        or v_buffer.dtype == torch.float32
    )
    use_bf16_pv = bool(
        (not use_fp32_pv)
        and (
            bf16_dot
            or decode_fp8_bytes
            or v_is_fp8
            or (q_extend.dtype != v_buffer.dtype)
        )
    )
    use_fp32_draft_pv = bool(v_extend.dtype in (torch.float16, torch.float32))
    block_d = max(16, triton.next_power_of_2(head_dim))

    k_buf_in = k_buffer.view(torch.uint8) if decode_fp8_bytes else k_buffer
    v_buf_in = v_buffer.view(torch.uint8) if decode_fp8_bytes else v_buffer
    qo_c = _as_contig_1d(qo_indptr)
    kv_c = _as_contig_1d(kv_indptr)
    kv_idx_ptr = _as_contig_1d(kv_indices) if kv_indices is not None else qo_c
    total_q = int(q_extend.shape[0])
    kv_indices_len = 0 if identity_kv_indices else int(kv_idx_ptr.shape[0])
    kv_pool_cap = min(int(k_buffer.shape[0]), int(v_buffer.shape[0]))
    eff_kv_bound = (
        0
        if kv_pool_cap <= 0
        else (kv_pool_cap if identity_kv_indices else kv_indices_len)
    )
    kv_pool_max = max(kv_pool_cap - 1, 0)

    _bispec_tree_verify_prefix_stage1_kernel[
        (bs * n_q_tiles, n_head_blocks, num_splits)
    ](
        q_extend,
        k_buf_in,
        v_buf_in,
        scale_f,
        k_scale_val,
        k_scale_ptr,
        qo_c,
        kv_c,
        kv_idx_ptr,
        att_out,
        att_m,
        att_l,
        num_splits,
        n_q_tiles,
        l_ext,
        total_q,
        eff_kv_bound,
        kv_pool_max,
        q_extend.stride(0),
        q_extend.stride(1),
        k_buf_in.stride(0),
        k_buf_in.stride(1),
        v_buf_in.stride(0),
        v_buf_in.stride(1),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_m.stride(0),
        att_m.stride(1),
        att_m.stride(2),
        KV_GROUP_NUM=kv_group,
        HEAD_BLOCKS_PER_KV=head_blocks_per_kv,
        G_TILE=g_tile,
        Q_TILE=q_tile,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_N=block_n,
        IDENTITY_KV_INDICES=bool(identity_kv_indices),
        K_SCALE_IS_TENSOR=k_scale_is_tensor,
        USE_BF16_QK=use_bf16_qk,
        USE_FP32_QK=use_fp32_qk,
        USE_BF16_PV=use_bf16_pv,
        USE_FP32_PV=use_fp32_pv,
        DECODE_FP8_BYTES=decode_fp8_bytes,
        num_warps=num_warps,
        num_stages=2,
    )

    resolved_mode = _resolve_mask_mode(custom_mask, mask_indptr, mask_mode, bs, l_ext)
    q_tile_s2 = 16
    block_n_draft = 16 if l_ext <= 16 else 32
    n_q_tiles_s2 = triton.cdiv(l_ext, q_tile_s2)

    if resolved_mode == 3:
        assert custom_mask is not None
        cm_ptr = _normalize_packed_bitmask(custom_mask, bs, l_ext)
        assert cm_ptr is not None
    elif custom_mask is not None:
        cm_ptr = (
            custom_mask if custom_mask.is_contiguous() else custom_mask.contiguous()
        )
    else:
        cm_ptr = q_extend
    cm_numel = 0 if custom_mask is None else int(cm_ptr.numel())
    mi_ptr = _as_contig_1d(mask_indptr) if mask_indptr is not None else qo_c
    sink_ptr = _as_contig_1d(sinks) if sinks is not None else q_extend

    _bispec_tree_verify_combine_stage2_kernel[(bs * n_q_tiles_s2 * h_q,)](
        att_out,
        att_m,
        att_l,
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        cm_ptr,
        mi_ptr,
        sink_ptr,
        scale_f,
        v_scale_val,
        v_scale_ptr,
        qo_c,
        kv_c,
        num_splits,
        n_q_tiles_s2,
        l_ext,
        total_q,
        eff_kv_bound,
        cm_numel,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_m.stride(0),
        att_m.stride(1),
        att_m.stride(2),
        q_extend.stride(0),
        q_extend.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        o_extend.stride(0),
        o_extend.stride(1),
        H_Q=h_q,
        KV_GROUP_NUM=kv_group,
        Q_TILE=q_tile_s2,
        BLOCK_N_DRAFT=block_n_draft,
        HEAD_DIM=head_dim,
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
        BLOCK_N_PREFIX=block_n,
        COMPACT_WIDTH=(l_ext if resolved_mode in (2, 3) else 0),
        MASK_MODE=resolved_mode,
        IS_CAUSAL=bool(is_causal),
        HAS_SINK=(sinks is not None),
        V_SCALE_IS_TENSOR=v_scale_is_tensor,
        USE_FP32_DRAFT_PV=use_fp32_draft_pv,
        num_warps=4,
        num_stages=2,
    )
    return True


def make_bispec_tree_verify_extend_fwd(
    fallback_extend_fwd: Callable[..., Any],
    *,
    max_bs: int | None = None,
    mask_mode: TreeMaskMode | int | None = TreeMaskMode.FULL_MASK,
    _force_fp8_byte_decode: bool = False,
) -> Callable[..., Any]:
    """Wrap ``TritonAttnBackend.extend_attention_fwd`` with BiSpec's split-KV fast path.

    Unsupported arguments, layouts, and non-compact ragged shapes delegate
    transparently to ``fallback_extend_fwd(*args, **kwargs)``; compact ragged
    batches with explicit nonuniform ``extend_seq_lens_cpu``, overlapping
    output/input views, invalid scale tensors, and missing nonidentity
    ``kv_indices`` raise ``ValueError`` upfront.

    Synchronization behavior:
    - CUDA-graph capture performs zero host synchronizations (callers guarantee
      monotonic non-decreasing ``qo_indptr`` during capture).
    - Eager ``bs > 1`` fast-path checks verify monotonic non-decreasing
      ``qo_indptr``; eager compact-mask eligibility without
      ``extend_seq_lens_cpu`` also synchronizes the ``qo_indptr`` uniformity
      check via ``.item()``.
    - Independently of ``extend_seq_lens_cpu``, eager compact fallback checks
      ``kv_indptr`` monotonicity and, when the CPU upper bound exceeds 64 Mi
      cells, synchronizes exact total cells via ``.item()`` and enforces
      ``<= INT32_MAX``.

    Fallback materialization:
    - Unsupported fallback FP8 KV operands with scalar scales and
      same-or-narrower output exponent range materialize to ``q_extend.dtype``
      (pre-SM89 FP8, NVIDIA ``float8_e4m3fnuz``, FP8 with ``head_dim < 32``).
    - Whenever folding CUDA-tensor ``k_scale``/``v_scale``, or when ``o_extend``
      has wider exponent range than ``q_extend`` (``float32`` O with
      ``float16``/``bfloat16`` Q, or ``bfloat16`` O with ``float16`` Q), ALL
      fallback ``Q/K/V/O`` and KV operands are promoted to ``float32``
      on-device (preserving untouched output rows and power-of-two rescaling
      CUDA ``|v_scale| > 1`` post-attention), preventing FP16/FP32 overflow.
    """

    def _wrapped_extend_attention_fwd(
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        is_causal,
        mask_indptr,
        max_len_extend,
        k_scale,
        v_scale,
        sm_scale=None,
        logit_cap=0.0,
        skip_prefix_custom_mask=True,
        sliding_window_size=-1,
        sinks=None,
        window_kv_offsets=None,
        xai_temperature_len=-1,
        lse_extend=None,
        skip_prefix=False,
        skip_extend=False,
        page_size: int = 1,
        score_mod=None,
        aux_tensors=None,
        extend_seq_lens_cpu=None,
        identity_kv_indices: bool = False,
        bf16_dot: bool = False,
        block_boundaries=None,
        **extra_kwargs,
    ):
        if o_extend.ndim == 3 and not _has_non_overlapping_3d_layout(o_extend):
            raise ValueError(
                f"o_extend must have unit innermost stride and non-overlapping rows, "
                f"got shape={tuple(o_extend.shape)}, strides={tuple(o_extend.stride())}"
            )
        for src_name, src_t in (
            ("q_extend", q_extend),
            ("k_extend", k_extend),
            ("v_extend", v_extend),
            ("k_buffer", k_buffer),
            ("v_buffer", v_buffer),
            ("qo_indptr", qo_indptr),
            ("kv_indptr", kv_indptr),
            ("kv_indices", kv_indices),
            ("custom_mask", custom_mask),
            ("mask_indptr", mask_indptr),
            ("sinks", sinks),
            (
                "k_scale",
                k_scale
                if isinstance(k_scale, torch.Tensor) and k_scale.is_cuda
                else None,
            ),
            (
                "v_scale",
                v_scale
                if isinstance(v_scale, torch.Tensor) and v_scale.is_cuda
                else None,
            ),
        ):
            if src_t is not None and _tensors_overlap(o_extend, src_t):
                raise ValueError(
                    f"o_extend must not alias live input operand {src_name!r}"
                )
        if not identity_kv_indices and kv_indices is None:
            raise ValueError(
                "kv_indices must not be None when identity_kv_indices=False"
            )
        if isinstance(k_scale, torch.Tensor):
            if k_scale.numel() != 1 or (
                k_scale.is_cuda and k_scale.device != q_extend.device
            ):
                raise ValueError(
                    f"k_scale tensor must have 1 element on CPU or {q_extend.device}, "
                    f"got device={k_scale.device}, numel={k_scale.numel()}"
                )
        if isinstance(v_scale, torch.Tensor):
            if v_scale.numel() != 1 or (
                v_scale.is_cuda and v_scale.device != q_extend.device
            ):
                raise ValueError(
                    f"v_scale tensor must have 1 element on CPU or {q_extend.device}, "
                    f"got device={v_scale.device}, numel={v_scale.numel()}"
                )
        qo_monotonic_verified = False
        if (
            qo_indptr.ndim == 1
            and qo_indptr.shape[0] > 2
            and not (q_extend.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            qo_c_chk = _as_contig_1d(qo_indptr)
            if not bool(torch.all(qo_c_chk[1:] >= qo_c_chk[:-1]).item()):
                raise ValueError(
                    "qo_indptr must be monotonic non-decreasing (disjoint output rows)"
                )
            qo_monotonic_verified = True
        if not extra_kwargs and bispec_tree_verify_splitkv_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            is_causal,
            mask_indptr,
            max_len_extend,
            k_scale,
            v_scale,
            sm_scale=sm_scale,
            logit_cap=logit_cap,
            skip_prefix_custom_mask=skip_prefix_custom_mask,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            window_kv_offsets=window_kv_offsets,
            xai_temperature_len=xai_temperature_len,
            lse_extend=lse_extend,
            skip_prefix=skip_prefix,
            skip_extend=skip_extend,
            page_size=page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            identity_kv_indices=identity_kv_indices,
            bf16_dot=bf16_dot,
            block_boundaries=block_boundaries,
            max_bs=max_bs,
            mask_mode=mask_mode,
            _force_fp8_byte_decode=_force_fp8_byte_decode,
            _qo_monotonic_verified=qo_monotonic_verified,
        ):
            return

        fb_qo_indptr = _as_contig_1d(qo_indptr)
        fb_kv_indptr = _as_contig_1d(kv_indptr)
        fb_kv_idx = _as_contig_opt_1d(kv_indices)
        fb_custom_mask = (
            custom_mask
            if (custom_mask is None or custom_mask.is_contiguous())
            else custom_mask.contiguous()
        )
        fb_mask_indptr = _as_contig_opt_1d(mask_indptr)
        fb_sinks = _as_contig_opt_1d(sinks)
        fb_window_kv_offsets = _as_contig_opt_1d(window_kv_offsets)
        if fb_custom_mask is not None:
            bs = int(fb_qo_indptr.shape[0] - 1)
            l_ext = int(max_len_extend)
            resolved = _resolve_mask_mode(
                fb_custom_mask, fb_mask_indptr, mask_mode, bs, l_ext
            )
            if resolved in (2, 3):
                compact_mode = (
                    TreeMaskMode.QLEN_ONLY
                    if resolved == 2
                    else TreeMaskMode.QLEN_ONLY_BITPACKING
                )
                cap_prefix = (
                    int(fb_kv_idx.shape[0])
                    if (not identity_kv_indices and fb_kv_idx is not None)
                    else int(k_buffer.shape[0])
                )
                capturing_fb = torch.cuda.is_current_stream_capturing()
                if (
                    not capturing_fb
                    and kv_indptr.ndim == 1
                    and kv_indptr.shape[0] >= bs + 1
                    and bs > 0
                ):
                    kv_i64 = fb_kv_indptr[: bs + 1].to(torch.int64)
                    if not bool(
                        torch.all(
                            (kv_i64[1:] >= kv_i64[:-1])
                            & (kv_i64[:-1] >= 0)
                            & (kv_i64[1:] <= cap_prefix)
                        ).item()
                    ):
                        raise ValueError(
                            "kv_indptr must be monotonic non-decreasing within "
                            f"[0, {cap_prefix}] for compact mask fallback"
                        )
                mask_kv_indptr = kv_indptr
                if (
                    capturing_fb
                    and kv_indptr.ndim == 1
                    and kv_indptr.shape[0] >= bs + 1
                    and bs > 0
                ):
                    # Construct effective KV pointers ONCE on-device and derive
                    # the expanded FULL_MASK from the exact same differences
                    # (zero host syncs, handles nonzero kv_indptr[0] cleanly).
                    eff_kv_i64 = _sanitize_captured_kv_indptr(
                        fb_kv_indptr, bs, cap_prefix
                    )
                    mask_kv_indptr = eff_kv_i64
                    fb_kv_indptr = eff_kv_i64.to(fb_kv_indptr.dtype)
                fb_custom_mask, fb_mask_indptr = _expand_compact_mask_to_full_mask(
                    fb_custom_mask,
                    mask_kv_indptr,
                    qo_indptr,
                    l_ext,
                    compact_mode,
                    cap_prefix_tokens=cap_prefix,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                )
                if sliding_window_size is not None and int(sliding_window_size) > 0:
                    woff_dtype = (
                        fb_window_kv_offsets.dtype
                        if fb_window_kv_offsets is not None
                        else torch.int32
                    )
                    fb_window_kv_offsets = torch.zeros(
                        (bs,), dtype=woff_dtype, device=fb_custom_mask.device
                    )

        fb_q, fb_k_ext, fb_v_ext, fb_o, fb_k_buf, fb_v_buf = (
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
        )
        fb_k_scale, fb_v_scale = k_scale, v_scale
        fb_v_post: torch.Tensor | None = None
        has_fp8_kv = (
            k_buffer.dtype in _FP8_DTYPES
            or v_buffer.dtype in _FP8_DTYPES
            or k_extend.dtype in _FP8_DTYPES
            or v_extend.dtype in _FP8_DTYPES
        )
        has_nvidia_fnuz = torch.version.hip is None and (
            k_buffer.dtype == torch.float8_e4m3fnuz
            or v_buffer.dtype == torch.float8_e4m3fnuz
            or k_extend.dtype == torch.float8_e4m3fnuz
            or v_extend.dtype == torch.float8_e4m3fnuz
        )
        has_small_d_fp8 = has_fp8_kv and (q_extend.shape[-1] < 32)
        needs_fp8_cast = (
            ((fp8_loads_from_bytes() or _force_fp8_byte_decode) and has_fp8_kv)
            or has_nvidia_fnuz
            or has_small_d_fp8
        )
        has_tensor_scale = isinstance(k_scale, torch.Tensor) or isinstance(
            v_scale, torch.Tensor
        )
        wider_range_out = (
            o_extend.dtype == torch.float32 and q_extend.dtype != torch.float32
        ) or (o_extend.dtype == torch.bfloat16 and q_extend.dtype == torch.float16)
        if needs_fp8_cast or has_tensor_scale or wider_range_out:
            (
                fb_q,
                fb_k_ext,
                fb_v_ext,
                fb_o,
                fb_k_buf,
                fb_v_buf,
                fb_kv_idx,
                fb_k_scale,
                fb_v_scale,
                fb_v_post,
            ) = _materialize_kv_for_fallback(
                q_extend,
                k_extend,
                v_extend,
                o_extend,
                k_buffer,
                v_buffer,
                fb_kv_idx,
                k_scale,
                v_scale,
                sm_scale=sm_scale,
                identity_kv_indices=identity_kv_indices,
                page_size=page_size,
                cast_fp8=needs_fp8_cast,
            )

        def _invoke_fallback(
            v_ext_arg: torch.Tensor,
            o_arg: torch.Tensor,
            v_buf_arg: torch.Tensor,
            lse_arg: Any,
        ) -> Any:
            return fallback_extend_fwd(
                fb_q,
                fb_k_ext,
                v_ext_arg,
                o_arg,
                fb_k_buf,
                v_buf_arg,
                fb_qo_indptr,
                fb_kv_indptr,
                fb_kv_idx,
                fb_custom_mask,
                is_causal,
                fb_mask_indptr,
                max_len_extend,
                fb_k_scale,
                fb_v_scale,
                sm_scale=sm_scale,
                logit_cap=logit_cap,
                skip_prefix_custom_mask=skip_prefix_custom_mask,
                sliding_window_size=sliding_window_size,
                sinks=fb_sinks,
                window_kv_offsets=fb_window_kv_offsets,
                xai_temperature_len=xai_temperature_len,
                lse_extend=lse_arg,
                skip_prefix=skip_prefix,
                skip_extend=skip_extend,
                page_size=page_size,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                identity_kv_indices=identity_kv_indices,
                bf16_dot=bf16_dot,
                block_boundaries=block_boundaries,
                **extra_kwargs,
            )

        if fb_v_post is not None and not (skip_prefix and skip_extend):
            # Separate unscaled prefix (V_buf) and unscaled draft (V_extend)
            # passes by attention linearity in V, applying v_scale purely in
            # the FP64 merge so V_buf * v_scale never overflows the attention
            # numerator, never couples to unrelated pool rows, and never shifts
            # independent draft values.
            if skip_prefix:
                ret = _invoke_fallback(
                    fb_v_ext, fb_o, torch.zeros_like(fb_v_buf), lse_extend
                )
                final_o = fb_o.to(o_extend.dtype)
            elif skip_extend:
                ret = _invoke_fallback(
                    torch.zeros_like(fb_v_ext), fb_o, fb_v_buf, lse_extend
                )
                final_o = (fb_o.to(torch.float64) * fb_v_post).to(o_extend.dtype)
            else:
                fb_o_draft = torch.empty_like(fb_o)
                ret = _invoke_fallback(
                    torch.zeros_like(fb_v_ext), fb_o, fb_v_buf, lse_extend
                )
                _invoke_fallback(fb_v_ext, fb_o_draft, torch.zeros_like(fb_v_buf), None)
                final_o = (
                    fb_o.to(torch.float64) * fb_v_post + fb_o_draft.to(torch.float64)
                ).to(o_extend.dtype)
            active_mask = _build_active_output_row_mask(
                fb_qo_indptr, int(o_extend.shape[0]), int(max_len_extend)
            )[:, None, None]
            o_extend.copy_(torch.where(active_mask, final_o, o_extend))
        else:
            ret = _invoke_fallback(fb_v_ext, fb_o, fb_v_buf, lse_extend)
            if fb_o is not o_extend:
                active_mask = _build_active_output_row_mask(
                    fb_qo_indptr, int(o_extend.shape[0]), int(max_len_extend)
                )[:, None, None]
                o_extend.copy_(
                    torch.where(active_mask, fb_o.to(o_extend.dtype), o_extend)
                )
        return ret

    return _wrapped_extend_attention_fwd


@torch.no_grad()
def warmup_bispec_tree_verify_attn(
    h_q: int,
    h_kv: int,
    head_dim: int,
    *,
    widths: Sequence[int] = (4, 8, 12, 16, 24, 32, 48),
    batch_sizes: Sequence[int] = (1, 2, 4),
    max_bs: int | None = None,
    kv_dtype: torch.dtype = torch.bfloat16,
    q_dtype: torch.dtype = torch.bfloat16,
    mask_modes: Sequence[TreeMaskMode | None] = (TreeMaskMode.FULL_MASK,),
    include_sinks: bool = False,
    device: str | torch.device = "cuda",
) -> None:
    """Pre-size stream-local workspaces and pre-warm Stage 1 & Stage 2 Triton kernels."""
    if not torch.cuda.is_available():
        return
    if not _is_supported_kv_dtype(kv_dtype) or q_dtype not in _SUPPORTED_Q_DTYPES:
        return
    dev, dev_idx = _normalize_device(device)
    if dev.type != "cuda" or dev_idx < 0:
        return
    clean_widths = sorted({int(w) for w in widths if int(w) > 0})
    clean_bs = sorted({int(b) for b in batch_sizes if int(b) > 0})
    if not clean_widths or not clean_bs:
        return

    eff_max_bs = max(clean_bs) if max_bs is None else max(max(clean_bs), int(max_bs))

    # Pre-size the normalized-device eager workspace from supplied shapes only
    # (leaving the 40 MiB floor budget to _TreeVerifyWorkspace.__init__).
    peak_rows = 1
    for bs in clean_bs + [eff_max_bs]:
        for w in clean_widths:
            _, _, _, _, sp, _ = _select_stage1_config(bs, h_q, h_kv, head_dim, w)
            peak_rows = max(peak_rows, bs * sp * w)
    ws = _get_eager_workspace(dev, h_q, head_dim, peak_rows)

    prefix_len = 64
    k_buf = torch.zeros(
        (eff_max_bs * prefix_len, h_kv, head_dim), dtype=kv_dtype, device=dev
    )
    v_buf = torch.zeros(
        (eff_max_bs * prefix_len, h_kv, head_dim), dtype=kv_dtype, device=dev
    )
    sinks_t = (
        torch.zeros((h_q,), dtype=torch.float32, device=dev) if include_sinks else None
    )

    # Derive minimal non-compact probe widths per batch size directly from
    # reachable (Q_TILE, BLOCK_N_PREFIX, BLOCK_N_DRAFT, num_splits==1,
    # stride-div16) tuples within the already-sized workspace budget so
    # serving-time prompt prefills and arbitrary tree widths hit zero JIT
    # recompiles without growing capacity.
    kv_group = h_q // h_kv
    g_tile_w = min(8, triton.next_power_of_2(kv_group))
    hb_per_kv = triton.cdiv(kv_group, g_tile_w)
    n_hb_w = h_kv * hb_per_kv
    max_rows_w = 64 if head_dim <= 128 else 32
    min_qt_w = max(1, triton.cdiv(16, g_tile_w))
    max_qt_w = max(min_qt_w, max_rows_w // g_tile_w)
    has_noncompact = any(m in (None, TreeMaskMode.FULL_MASK) for m in mask_modes)
    align_step = 16 // math.gcd(16, head_dim)

    seen_specializations: set[tuple[Any, ...]] = set()
    for bs in clean_bs:
        kv_indptr = torch.arange(
            0, (bs + 1) * prefix_len, prefix_len, dtype=torch.int32, device=dev
        )
        kv_indices = torch.arange(bs * prefix_len, dtype=torch.int32, device=dev)
        bs_probes = set(clean_widths)
        if has_noncompact:
            # Enumerate one complete alignment period (<= 16 consecutive widths,
            # deduplicated by spec_key before launch) across every reachable
            # (Q_TILE, BLOCK_N_DRAFT, num_splits) regime for this batch size.
            regime_bounds: list[tuple[int, int]] = []
            qt = min_qt_w
            while qt <= max_qt_w:
                w_lo = 1 if qt == min_qt_w else (qt // 2) + 1
                w_hi = qt if qt < max_qt_w else max(16, qt)
                if w_lo <= 16:
                    regime_bounds.append((w_lo, min(16, w_hi)))
                if qt == max_qt_w or w_hi >= 17:
                    regime_bounds.append(
                        (max(17, w_lo), max(17, w_lo) + align_step - 1)
                    )
                qt *= 2
            for cta_thresh in (8, 32, 64):
                need_tiles = (cta_thresh // max(1, bs * n_hb_w)) + 1
                w_split = max(
                    1 if max_qt_w == min_qt_w else (max_qt_w // 2) + 1,
                    (need_tiles - 1) * max_qt_w + 1,
                )
                if w_split <= 16:
                    regime_bounds.append((w_split, 16))
                w_hi_s = max(17, w_split)
                regime_bounds.append((w_hi_s, w_hi_s + align_step - 1))
            for w_lo, w_hi in regime_bounds:
                w_end = min(w_hi, w_lo + align_step - 1)
                for w_al in range(w_lo, w_end + 1):
                    bs_probes.add(w_al)
        for w in sorted(bs_probes):
            is_synthetic = w not in clean_widths
            g_t, hb_kv, q_t, bn, n_sp, _ = _select_stage1_config(
                bs, h_q, h_kv, head_dim, w
            )
            if is_synthetic and bs * n_sp * w > ws.cap_rows:
                continue
            q_t2 = 16
            bn_d = 16 if w <= 16 else 32
            for mode in mask_modes:
                if is_synthetic and mode not in (None, TreeMaskMode.FULL_MASK):
                    continue
                m_key = -1 if mode is None else int(mode)
                compact_w_key = (
                    w
                    if mode
                    in (TreeMaskMode.QLEN_ONLY, TreeMaskMode.QLEN_ONLY_BITPACKING)
                    else 0
                )

                def _sflags(v: int) -> tuple[bool, bool]:
                    return (v == 1, (v % 16) == 0)

                s_ol = head_dim
                s_os = w * s_ol
                s_oh = n_sp * s_os
                s_ob = h_q * s_oh
                spec_key = (
                    g_t,
                    hb_kv,
                    q_t,
                    bn,
                    q_t2,
                    bn_d,
                    _sflags(n_sp),
                    _sflags(s_os),
                    _sflags(s_oh),
                    _sflags(s_ob),
                    m_key,
                    compact_w_key,
                )
                if spec_key in seen_specializations:
                    continue
                seen_specializations.add(spec_key)

                q = torch.zeros((bs * w, h_q, head_dim), dtype=q_dtype, device=dev)
                ke = torch.zeros((bs * w, h_kv, head_dim), dtype=q_dtype, device=dev)
                ve = torch.zeros((bs * w, h_kv, head_dim), dtype=q_dtype, device=dev)
                o = torch.empty_like(q)
                qo_indptr = torch.arange(
                    0, (bs + 1) * w, w, dtype=torch.int32, device=dev
                )
                if mode is None:
                    cm = None
                    mi = None
                    call_mode = TreeMaskMode.FULL_MASK
                elif mode == TreeMaskMode.FULL_MASK:
                    cm = torch.ones(
                        (bs * w * (prefix_len + w),), dtype=torch.bool, device=dev
                    )
                    mi = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * (
                        w * (prefix_len + w)
                    )
                    call_mode = TreeMaskMode.FULL_MASK
                elif mode == TreeMaskMode.QLEN_ONLY:
                    cm = torch.ones((bs * w * w,), dtype=torch.bool, device=dev)
                    mi = None
                    call_mode = TreeMaskMode.QLEN_ONLY
                else:
                    if w > 32:
                        continue
                    cm = torch.ones((bs * w,), dtype=torch.uint32, device=dev)
                    mi = None
                    call_mode = TreeMaskMode.QLEN_ONLY_BITPACKING

                bispec_tree_verify_splitkv_fwd(
                    q,
                    ke,
                    ve,
                    o,
                    k_buf,
                    v_buf,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    cm,
                    True,
                    mi,
                    w,
                    1.0,
                    1.0,
                    sinks=sinks_t,
                    extend_seq_lens_cpu=[w] * bs,
                    max_bs=(None if is_synthetic else eff_max_bs),
                    mask_mode=call_mode,
                )
