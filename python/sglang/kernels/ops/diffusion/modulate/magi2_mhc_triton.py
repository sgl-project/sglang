# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for MAGI-2-Base mHC (_HyperConnection) and attention gating.

All kernels are portable across NVIDIA CUDA, AMD ROCm (HIP/CDNA4), and Ascend NPU
(for pre-mix, pre-mix+RMSNorm, and post-mix) and preserve the exact FP32 accumulation
and BF16 rounding boundaries of ``magi2_base.py``:
  - ``magi2_mhc_pre_mix``: single-pass RMSNorm + FP32 modality projection (via
    exact 3-term BF16 decomposition on tensor cores for BF16 streams) + bias +
    20-iteration row-softmax Sinkhorn + ``pre``-weighted stream contraction.
  - ``magi2_mhc_post_mix``: single-pass ``mix @ streams + post * y`` residual update.
  - ``magi2_unmerge_perm_head_gate``: fused Ulysses head-unmerge + row ``perm``
    gather + FP32 per-head gating into contiguous ``[T, H * D]`` BF16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

if torch.version.cuda is not None or torch.version.hip is not None:
    from triton.language.extra.cuda import libdevice
else:
    libdevice = None

_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ACL_FORMAT_ND = 2


def _is_npu_nd(t: torch.Tensor) -> bool:
    import torch_npu

    return int(torch_npu.get_npu_format(t)) == _ACL_FORMAT_ND


def _ensure_npu_nd(t: torch.Tensor) -> torch.Tensor:
    import torch_npu

    if int(torch_npu.get_npu_format(t)) != _ACL_FORMAT_ND:
        return torch_npu.npu_format_cast(t, _ACL_FORMAT_ND).contiguous()
    return t if t.is_contiguous() else t.contiguous()


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 48)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except Exception:
        return 48


_IS_HIP = torch.version.hip is not None

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    _HAS_GLUON = True
except ImportError:
    _HAS_GLUON = False


@triton.jit
def _bf16x3_acc(s_bf16, w_row_base, k_offs, wm, acc):
    w_f = tl.load(w_row_base + k_offs[None, :], mask=wm, other=0.0).to(tl.float32)
    w0 = w_f.to(tl.bfloat16)
    r1 = w_f - w0.to(tl.float32)
    w1 = r1.to(tl.bfloat16)
    w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(s_bf16, tl.trans(w0), acc=acc)
    acc = tl.dot(s_bf16, tl.trans(w1), acc=acc)
    return tl.dot(s_bf16, tl.trans(w2), acc=acc)


@triton.jit
def _contract4_chunk(base_s, c_offs, p0, p1, p2, p3, C: tl.constexpr):
    in_dtype = base_s.dtype.element_ty
    return (
        (
            p0 * tl.load(base_s + 0 * C + c_offs).to(tl.float32)
            + p1 * tl.load(base_s + 1 * C + c_offs).to(tl.float32)
            + p2 * tl.load(base_s + 2 * C + c_offs).to(tl.float32)
            + p3 * tl.load(base_s + 3 * C + c_offs).to(tl.float32)
        )
        .to(in_dtype)
        .to(tl.float32)
    )


@triton.jit(do_not_specialize=["T"])
def _mhc_rms_proj_splitk_bf16x3_kernel(
    streams_ptr,
    weight_ptr,
    ids_ptr,
    part_logits_ptr,
    part_sq_ptr,
    T,
    K: tl.constexpr,
    OUT_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    DEFER_SQ: tl.constexpr,
):
    """BF16-stream RMSNorm + FP32 modality projection using exact bf16x3 MFMA.

    Splitting FP32 ``weight`` on the fly in registers into 3 BF16 terms (8+8+8
    mantissa bits) runs on native BF16 tensor cores at full FP32 accuracy
    (``rel_l2 ~ 1e-6``) without allocating extra weight copies or a 550+ MB FP32
    activation tensor. Uses a 1D linearized grid (avoids the 65,535 ``grid.y``
    limit) and a zero-sync uniform-tile modality fast path so sorted ``m=3``
    runs at the exact same speed and register count as ``m=1``.
    """
    pid = tl.program_id(0).to(tl.int64)
    pid_k = pid % SPLIT_K
    pid_m = pid // SPLIT_K

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_offs < T
    row_i64 = row_offs.to(tl.int64)

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < OUT_DIM
    n_i64 = n_offs.to(tl.int64)

    k_per_split: tl.constexpr = (
        ((K + SPLIT_K - 1) // SPLIT_K + BLOCK_K - 1) // BLOCK_K * BLOCK_K
    )
    k_start = (pid_k * k_per_split).to(tl.int32)
    k_end = tl.minimum(k_start + k_per_split, K).to(tl.int32)
    stride_mod: tl.constexpr = OUT_DIM * K

    if NUM_MODALITY == 1:
        w_base_ptr = weight_ptr
        uniform_mod = True
    elif IDS_SCALAR:
        w_base_ptr = weight_ptr + tl.load(ids_ptr).to(tl.int64) * stride_mod
        uniform_mod = True
    else:
        first_id = tl.load(ids_ptr + pid_m * BLOCK_M).to(tl.int64)
        m_ids = tl.load(ids_ptr + row_i64, mask=row_mask, other=first_id).to(tl.int64)
        m_min = tl.min(m_ids, axis=0)
        m_max = tl.max(m_ids, axis=0)
        uniform_mod = m_min == m_max
        w_base_ptr = weight_ptr + m_min * stride_mod

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if DEFER_SQ:
        sq_tile = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    else:
        sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k_step = tl.arange(0, BLOCK_K)
    s_row_base = streams_ptr + row_i64[:, None] * K

    if NUM_MODALITY == 1 or IDS_SCALAR or uniform_mod:
        w_row_base = w_base_ptr + n_i64[:, None] * K
        k_cur = k_start
        while k_cur < k_end:
            k_offs = k_cur + k_step
            if EVEN_K:
                sm = row_mask[:, None]
                wm = n_mask[:, None]
            else:
                k_mask = k_offs < k_end
                sm = row_mask[:, None] & k_mask[None, :]
                wm = n_mask[:, None] & k_mask[None, :]

            s_bf16 = tl.load(s_row_base + k_offs[None, :], mask=sm, other=0.0)
            s_f = s_bf16.to(tl.float32)
            if DEFER_SQ:
                sq_tile += s_f * s_f
            else:
                sum_sq += tl.sum(s_f * s_f, axis=1)

            acc = _bf16x3_acc(s_bf16, w_row_base, k_offs, wm, acc)
            k_cur += BLOCK_K
    else:
        k_cur = k_start
        while k_cur < k_end:
            k_offs = k_cur + k_step
            if EVEN_K:
                sm = row_mask[:, None]
                wm = n_mask[:, None]
            else:
                k_mask = k_offs < k_end
                sm = row_mask[:, None] & k_mask[None, :]
                wm = n_mask[:, None] & k_mask[None, :]

            s_bf16 = tl.load(s_row_base + k_offs[None, :], mask=sm, other=0.0)
            s_f = s_bf16.to(tl.float32)
            if DEFER_SQ:
                sq_tile += s_f * s_f
            else:
                sum_sq += tl.sum(s_f * s_f, axis=1)

            for mod in range(NUM_MODALITY):
                w_row_base = weight_ptr + mod * stride_mod + n_i64[:, None] * K
                z = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                z = _bf16x3_acc(s_bf16, w_row_base, k_offs, wm, z)
                acc += tl.where(m_ids[:, None] == mod, z, 0.0)
            k_cur += BLOCK_K

    if DEFER_SQ:
        sum_sq = tl.sum(sq_tile, axis=1)

    tl.store(
        part_logits_ptr
        + (row_i64[:, None] * SPLIT_K + pid_k) * OUT_DIM
        + n_offs[None, :],
        acc,
        mask=row_mask[:, None] & n_mask[None, :],
    )
    tl.store(part_sq_ptr + row_i64 * SPLIT_K + pid_k, sum_sq, mask=row_mask)


@triton.jit(do_not_specialize=["T", "K"])
def _mhc_rms_proj_splitk_generic_kernel(
    streams_ptr,
    weight_ptr,
    ids_ptr,
    part_logits_ptr,
    part_sq_ptr,
    T,
    K,
    OUT_DIM: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fallback FP32-dot kernel for non-BF16 streams or fragmented unsorted modalities."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    K64 = K.to(tl.int64)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_offs < T
    row_i64 = row_offs.to(tl.int64)

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < OUT_DIM
    n_i64 = n_offs.to(tl.int64)

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_per_split = tl.cdiv(k_per_split, BLOCK_K) * BLOCK_K
    k_start = (pid_k * k_per_split).to(tl.int32)
    k_end = tl.minimum(k_start + k_per_split, K).to(tl.int32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k_step = tl.arange(0, BLOCK_K)
    stride_mod = OUT_DIM * K64
    s_row_base = streams_ptr + row_i64[:, None] * K64

    if NUM_MODALITY == 1:
        w_row_base = weight_ptr + n_i64[:, None] * K64
        k_cur = k_start
        while k_cur < k_end:
            k_offs = k_cur + k_step
            k_mask = k_offs < k_end
            s = tl.load(
                s_row_base + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_sq += tl.sum(s * s, axis=1)
            w = tl.load(
                w_row_base + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(s, tl.trans(w), acc=acc, input_precision="ieee")
            k_cur += BLOCK_K
    else:
        m_ids = tl.load(ids_ptr + row_i64, mask=row_mask, other=0).to(tl.int64)
        k_cur = k_start
        while k_cur < k_end:
            k_offs = k_cur + k_step
            k_mask = k_offs < k_end
            s = tl.load(
                s_row_base + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_sq += tl.sum(s * s, axis=1)
            for m in tl.static_range(NUM_MODALITY):
                w = tl.load(
                    weight_ptr
                    + m * stride_mod
                    + n_i64[:, None] * K64
                    + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                prod = tl.dot(s, tl.trans(w), input_precision="ieee")
                acc += tl.where(m_ids[:, None] == m, prod, 0.0)
            k_cur += BLOCK_K

    tl.store(
        part_logits_ptr
        + (row_i64[:, None] * SPLIT_K + pid_k) * OUT_DIM
        + n_offs[None, :],
        acc,
        mask=row_mask[:, None] & n_mask[None, :],
    )
    tl.store(part_sq_ptr + row_i64 * SPLIT_K + pid_k, sum_sq, mask=row_mask)


@triton.jit
def _store_sinkhorn(
    res_logits,
    mix_out_ptr,
    t_i64,
    t_mask,
    ij_mask,
    sinkhorn_eps,
    sinkhorn_iters,
    NUM_STREAM: tl.constexpr,
    N_PAD: tl.constexpr,
):
    i_offs = tl.arange(0, N_PAD)
    j_offs = tl.arange(0, N_PAD)
    if NUM_STREAM != N_PAD:
        res_logits = tl.where(ij_mask[None, :, :], res_logits, float("-inf"))

    row_max = tl.max(res_logits, axis=2)
    exps = tl.exp(res_logits - row_max[:, :, None])
    if NUM_STREAM != N_PAD:
        exps = tl.where(ij_mask[None, :, :], exps, 0.0)
    row_sum = tl.sum(exps, axis=2)
    mix = tl.fdiv(exps, row_sum[:, :, None], ieee_rounding=True) + sinkhorn_eps
    if NUM_STREAM != N_PAD:
        mix = tl.where(ij_mask[None, :, :], mix, 0.0)

    for _ in range(sinkhorn_iters):
        c_sum = tl.sum(mix, axis=1) + sinkhorn_eps
        mix = tl.fdiv(mix, c_sum[:, None, :], ieee_rounding=True)
        if NUM_STREAM != N_PAD:
            mix = tl.where(ij_mask[None, :, :], mix, 0.0)
        r_sum = tl.sum(mix, axis=2) + sinkhorn_eps
        mix = tl.fdiv(mix, r_sum[:, :, None], ieee_rounding=True)
        if NUM_STREAM != N_PAD:
            mix = tl.where(ij_mask[None, :, :], mix, 0.0)

    tl.store(
        mix_out_ptr
        + t_i64[:, None, None] * (NUM_STREAM * NUM_STREAM)
        + (i_offs[:, None] * NUM_STREAM + j_offs[None, :])[None, :, :],
        mix.to(tl.bfloat16),
        mask=t_mask[:, None, None] & ij_mask[None, :, :],
    )


@triton.jit(do_not_specialize=["T", "K"])
def _mhc_reduce_sinkhorn_kernel(
    part_logits_ptr,
    part_sq_ptr,
    bias_ptr,
    pre_out_ptr,
    post_out_ptr,
    mix_out_ptr,
    T,
    K,
    eps,
    sinkhorn_eps,
    sinkhorn_iters,
    NUM_STREAM: tl.constexpr,
    N_PAD: tl.constexpr,
    OUT_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Reduce split-K partial sums, apply inv_rms + bias, and run row-softmax Sinkhorn."""
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t_i64 = t_offs.to(tl.int64)

    sum_sq = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        sum_sq += tl.load(
            part_sq_ptr + t_i64 * SPLIT_K + sk,
            mask=t_mask,
            other=0.0,
        )
    inv_rms = tl.rsqrt(sum_sq / K.to(tl.float32) + eps)

    n_offs = tl.arange(0, N_PAD)
    n_mask = n_offs < NUM_STREAM

    pre_raw = tl.zeros((BLOCK_T, N_PAD), dtype=tl.float32)
    post_raw = tl.zeros((BLOCK_T, N_PAD), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        base = (t_i64[:, None] * SPLIT_K + sk) * OUT_DIM
        pre_raw += tl.load(
            part_logits_ptr + base + n_offs[None, :],
            mask=t_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        post_raw += tl.load(
            part_logits_ptr + base + NUM_STREAM + n_offs[None, :],
            mask=t_mask[:, None] & n_mask[None, :],
            other=0.0,
        )

    pre_bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0)
    post_bias = tl.load(bias_ptr + NUM_STREAM + n_offs, mask=n_mask, other=0.0)

    pre_logits = pre_raw * inv_rms[:, None] + pre_bias[None, :]
    post_logits = post_raw * inv_rms[:, None] + post_bias[None, :]

    pre_bf16 = tl.sigmoid(pre_logits).to(tl.bfloat16)
    post_bf16 = (2.0 * tl.sigmoid(post_logits)).to(tl.bfloat16)

    tl.store(
        pre_out_ptr + t_i64[:, None] * NUM_STREAM + n_offs[None, :],
        pre_bf16,
        mask=t_mask[:, None] & n_mask[None, :],
    )
    tl.store(
        post_out_ptr + t_i64[:, None] * NUM_STREAM + n_offs[None, :],
        post_bf16,
        mask=t_mask[:, None] & n_mask[None, :],
    )

    i_offs = tl.arange(0, N_PAD)
    j_offs = tl.arange(0, N_PAD)
    ij_mask = (i_offs[:, None] < NUM_STREAM) & (j_offs[None, :] < NUM_STREAM)
    res_col = 2 * NUM_STREAM + i_offs[:, None] * NUM_STREAM + j_offs[None, :]

    res_raw = tl.zeros((BLOCK_T, N_PAD, N_PAD), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        base = (t_i64[:, None, None] * SPLIT_K + sk) * OUT_DIM
        res_raw += tl.load(
            part_logits_ptr + base + res_col[None, :, :],
            mask=t_mask[:, None, None] & ij_mask[None, :, :],
            other=0.0,
        )

    res_bias = tl.load(bias_ptr + res_col, mask=ij_mask, other=0.0)
    res_logits = res_raw * inv_rms[:, None, None] + res_bias[None, :, :]
    _store_sinkhorn(
        res_logits,
        mix_out_ptr,
        t_i64,
        t_mask,
        ij_mask,
        sinkhorn_eps,
        sinkhorn_iters,
        NUM_STREAM,
        N_PAD,
    )


@triton.jit(do_not_specialize=["T"])
def _mhc_pre_mix_kernel(
    streams_ptr,
    pre_ptr,
    out_ptr,
    T,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_C: tl.constexpr,
    EVEN_C: tl.constexpr,
):
    """Contract ``x[t, c] = (sum_i pre[t, i].f32 * streams[t, i, c].f32).to(bf16)``."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % NUM_C
    t = pid // NUM_C
    c_base = c_tile * BLOCK_C
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = (c_base + c_offs) < C

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    base_s = streams_ptr + t * (NUM_STREAM * C) + c_base
    base_p = pre_ptr + t * NUM_STREAM
    for i in tl.static_range(NUM_STREAM):
        w = tl.load(base_p + i).to(tl.float32)
        if EVEN_C:
            s = tl.load(base_s + i * C + c_offs).to(tl.float32)
        else:
            s = tl.load(base_s + i * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc += w * s

    if EVEN_C:
        tl.store(
            out_ptr + t * C + c_base + c_offs,
            acc.to(out_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            out_ptr + t * C + c_base + c_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )


@triton.jit(do_not_specialize=["T"])
def _mhc_pre_mix_rmsnorm_chunked_kernel(
    streams_ptr,
    pre_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    eps,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
):
    """Fused 4-stream pre_mix + ModalityRMSNorm for three or six full chunks."""
    t = tl.program_id(0).to(tl.int64)
    base_s = streams_ptr + t * (4 * C)
    base_p = pre_ptr + t * 4
    p0 = tl.load(base_p + 0).to(tl.float32)
    p1 = tl.load(base_p + 1).to(tl.float32)
    p2 = tl.load(base_p + 2).to(tl.float32)
    p3 = tl.load(base_p + 3).to(tl.float32)

    if NUM_MODALITY == 1:
        w_row = w_ptr
    elif IDS_SCALAR:
        w_row = w_ptr + tl.load(ids_ptr).to(tl.int64) * C
    else:
        w_row = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C

    # Keep each rounded chunk live and reduce their sums left to right.
    CHUNKS: tl.constexpr = C // BLOCK_C
    lanes = tl.arange(0, BLOCK_C)
    chunks = ()
    for i in tl.static_range(CHUNKS):
        x = _contract4_chunk(base_s, i * BLOCK_C + lanes, p0, p1, p2, p3, C)
        chunks += (x,)

    sum_sq = tl.sum(chunks[0] * chunks[0], axis=0)
    for i in tl.static_range(1, CHUNKS):
        sum_sq += tl.sum(chunks[i] * chunks[i], axis=0)
    rstd = tl.rsqrt(sum_sq * (1.0 / C) + eps)

    out_row = out_ptr + t * C
    for i in tl.static_range(CHUNKS):
        c = i * BLOCK_C + lanes
        weight = tl.load(w_row + c).to(tl.float32)
        tl.store(
            out_row + c, ((chunks[i] * rstd) * weight).to(out_ptr.dtype.element_ty)
        )


@triton.jit(do_not_specialize=["T"])
def _mhc_pre_mix_rmsnorm_1pass_kernel(
    streams_ptr,
    pre_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    eps,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
):
    """Generic 1-pass fused pre_mix + ModalityRMSNorm for ``C <= 8192``."""
    t = tl.program_id(0).to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    base_s = streams_ptr + t * (NUM_STREAM * C)
    base_p = pre_ptr + t * NUM_STREAM
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in tl.static_range(NUM_STREAM):
        p = tl.load(base_p + i).to(tl.float32)
        s = tl.load(base_s + i * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc += p * s
    x = acc.to(streams_ptr.dtype.element_ty).to(tl.float32)
    x = tl.where(c_mask, x, 0.0)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / C) + eps)

    if NUM_MODALITY == 1:
        w_row = w_ptr
    elif IDS_SCALAR:
        w_row = w_ptr + tl.load(ids_ptr).to(tl.int64) * C
    else:
        w_row = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C
    w = tl.load(w_row + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + t * C + c_offs,
        ((x * rstd) * w).to(out_ptr.dtype.element_ty),
        mask=c_mask,
    )


if _HAS_GLUON:

    @gluon.jit
    def _mhc_pre_mix_rms_gluon_kernel(
        streams_ptr,
        pre_ptr,
        w_ptr,
        ids_ptr,
        out_ptr,
        eps,
        CHUNK_K: gl.constexpr,
        NW: gl.constexpr,
        IDS_SCALAR: gl.constexpr = False,
    ):
        """0-ULP fused 4-stream BF16 pre_mix + 6144-wide CUDA-ordered RMSNorm.

        Uses 128-bit vectorized loads/stores (``CHUNK_K=8, NW=4``) and a 12 KB
        shared-memory buffer (``3 x [16, 128]`` BF16) to hold the rounded BF16
        pre-mix activations on-chip, eliminating the ``[T, 6144]`` HBM round-trip
        while matching ``torch.bmm -> bf16 -> Magi2ModalityRMSNorm`` bit-for-bit.
        """
        WIDTH: gl.constexpr = 6144
        STRIDE: gl.constexpr = 128
        SUB: gl.constexpr = 16 // CHUNK_K
        row = gl.program_id(0).to(gl.int64)

        SPT_C: gl.constexpr = (CHUNK_K * STRIDE) // (32 * NW)
        TPW_C: gl.constexpr = STRIDE // SPT_C
        TPW_K: gl.constexpr = 32 // TPW_C
        vec_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, SPT_C],
            threads_per_warp=[TPW_K, TPW_C],
            warps_per_cta=[NW, 1],
            order=[1, 0],
        )
        SPT_1D: gl.constexpr = STRIDE // (32 * NW)
        acc_2d_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, SPT_1D],
            threads_per_warp=[1, 32],
            warps_per_cta=[1, NW],
            order=[1, 0],
        )
        warp_bases: gl.constexpr = [[0, 0, 0]] * (NW.bit_length() - 1)
        red_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1], [0, 1, 0]],
            lane_bases=[[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]],
            warp_bases=warp_bases,
            block_bases=[],
            shape=[32, 2, 2],
        )
        smem_2d: gl.constexpr = gl.SwizzledSharedLayout(
            vec=SPT_C, per_phase=1, max_phase=1, order=[1, 0]
        )
        smem_1d: gl.constexpr = gl.SwizzledSharedLayout(
            vec=4, per_phase=1, max_phase=1, order=[1, 0]
        )
        x0_smem = gl.allocate_shared_memory(gl.bfloat16, [16, STRIDE], smem_2d)
        x1_smem = gl.allocate_shared_memory(gl.bfloat16, [16, STRIDE], smem_2d)
        x2_smem = gl.allocate_shared_memory(gl.bfloat16, [16, STRIDE], smem_2d)
        acc_smem = gl.allocate_shared_memory(gl.float32, [1, STRIDE], smem_1d)

        p_base = pre_ptr + row * 4
        p0 = gl.load(p_base + 0).to(gl.float32)
        p1 = gl.load(p_base + 1).to(gl.float32)
        p2 = gl.load(p_base + 2).to(gl.float32)
        p3 = gl.load(p_base + 3).to(gl.float32)

        k_idx = gl.arange(0, CHUNK_K, layout=gl.SliceLayout(1, vec_layout))[:, None]
        c_idx = gl.arange(0, STRIDE, layout=gl.SliceLayout(0, vec_layout))[None, :]
        kc_off = k_idx * STRIDE + c_idx
        s_base = streams_ptr + row * (4 * WIDTH) + kc_off
        out_base = out_ptr + row * WIDTH + kc_off

        for g in gl.static_range(SUB):
            off0 = g * (CHUNK_K * STRIDE)
            s0 = gl.load(s_base + 0 * WIDTH + off0).to(gl.float32)
            s1 = gl.load(s_base + 1 * WIDTH + off0).to(gl.float32)
            s2 = gl.load(s_base + 2 * WIDTH + off0).to(gl.float32)
            s3 = gl.load(s_base + 3 * WIDTH + off0).to(gl.float32)
            x0_smem.slice(g * CHUNK_K, CHUNK_K, dim=0).store(
                (((p0 * s0 + p1 * s1) + p2 * s2) + p3 * s3).to(gl.bfloat16)
            )
        for g in gl.static_range(SUB):
            off1 = 2048 + g * (CHUNK_K * STRIDE)
            s0 = gl.load(s_base + 0 * WIDTH + off1).to(gl.float32)
            s1 = gl.load(s_base + 1 * WIDTH + off1).to(gl.float32)
            s2 = gl.load(s_base + 2 * WIDTH + off1).to(gl.float32)
            s3 = gl.load(s_base + 3 * WIDTH + off1).to(gl.float32)
            x1_smem.slice(g * CHUNK_K, CHUNK_K, dim=0).store(
                (((p0 * s0 + p1 * s1) + p2 * s2) + p3 * s3).to(gl.bfloat16)
            )
        for g in gl.static_range(SUB):
            off2 = 4096 + g * (CHUNK_K * STRIDE)
            s0 = gl.load(s_base + 0 * WIDTH + off2).to(gl.float32)
            s1 = gl.load(s_base + 1 * WIDTH + off2).to(gl.float32)
            s2 = gl.load(s_base + 2 * WIDTH + off2).to(gl.float32)
            s3 = gl.load(s_base + 3 * WIDTH + off2).to(gl.float32)
            x2_smem.slice(g * CHUNK_K, CHUNK_K, dim=0).store(
                (((p0 * s0 + p1 * s1) + p2 * s2) + p3 * s3).to(gl.bfloat16)
            )

        acc = gl.zeros([1, STRIDE], gl.float32, acc_2d_layout)
        for k in gl.static_range(16):
            x = x0_smem.slice(k, 1, dim=0).load(acc_2d_layout).to(gl.float32)
            acc += x * x
        for k in gl.static_range(16):
            x = x1_smem.slice(k, 1, dim=0).load(acc_2d_layout).to(gl.float32)
            acc += x * x
        for k in gl.static_range(16):
            x = x2_smem.slice(k, 1, dim=0).load(acc_2d_layout).to(gl.float32)
            acc += x * x

        acc_smem.store(acc)
        ac, bd = gl.split(acc_smem.reshape([32, 2, 2]).load(red_layout))
        a, c = gl.split(ac)
        b, d = gl.split(bd)
        inv = gl.rsqrt(gl.sum(((a + b) + c) + d, axis=0) * (1.0 / WIDTH) + eps)

        if ids_ptr is not None:
            mod = (
                gl.load(ids_ptr).to(gl.int64)
                if IDS_SCALAR
                else gl.load(ids_ptr + row).to(gl.int64)
            )
            w_ptr += mod * WIDTH
        w_base = w_ptr + kc_off
        for g in gl.static_range(SUB):
            off0 = g * (CHUNK_K * STRIDE)
            x = (
                x0_smem.slice(g * CHUNK_K, CHUNK_K, dim=0)
                .load(vec_layout)
                .to(gl.float32)
            )
            w = gl.load(w_base + off0).to(gl.float32)
            gl.store(out_base + off0, (x * inv * w).to(gl.bfloat16))
        for g in gl.static_range(SUB):
            off1 = 2048 + g * (CHUNK_K * STRIDE)
            x = (
                x1_smem.slice(g * CHUNK_K, CHUNK_K, dim=0)
                .load(vec_layout)
                .to(gl.float32)
            )
            w = gl.load(w_base + off1).to(gl.float32)
            gl.store(out_base + off1, (x * inv * w).to(gl.bfloat16))
        for g in gl.static_range(SUB):
            off2 = 4096 + g * (CHUNK_K * STRIDE)
            x = (
                x2_smem.slice(g * CHUNK_K, CHUNK_K, dim=0)
                .load(vec_layout)
                .to(gl.float32)
            )
            w = gl.load(w_base + off2).to(gl.float32)
            gl.store(out_base + off2, (x * inv * w).to(gl.bfloat16))


@triton.jit
def _mhc_pre_mix_rms_triton_kernel(
    streams_ptr,
    pre_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    eps,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    IDS_SCALAR: tl.constexpr = False,
):
    """Portable 0-ULP Triton fallback for fused 4-stream pre_mix + 6144-wide RMSNorm."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    rm = rows < T
    cols = tl.arange(0, STRIDE)
    s_base = streams_ptr + rows[:, None] * (4 * WIDTH) + cols[None, :]
    p_base = pre_ptr + rows * 4
    out_base = out_ptr + rows[:, None] * WIDTH + cols[None, :]

    p0 = tl.load(p_base + 0, mask=rm, other=0.0).to(tl.float32)[:, None]
    p1 = tl.load(p_base + 1, mask=rm, other=0.0).to(tl.float32)[:, None]
    p2 = tl.load(p_base + 2, mask=rm, other=0.0).to(tl.float32)[:, None]
    p3 = tl.load(p_base + 3, mask=rm, other=0.0).to(tl.float32)[:, None]

    acc = tl.zeros((BLOCK_T, STRIDE), tl.float32)
    for k in tl.static_range(WIDTH // STRIDE):
        off = k * STRIDE
        s0 = tl.load(
            s_base + 0 * WIDTH + off,
            mask=rm[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s1 = tl.load(
            s_base + 1 * WIDTH + off,
            mask=rm[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s2 = tl.load(
            s_base + 2 * WIDTH + off,
            mask=rm[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s3 = tl.load(
            s_base + 3 * WIDTH + off,
            mask=rm[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x_b = (((p0 * s0 + p1 * s1) + p2 * s2) + p3 * s3).to(tl.bfloat16)
        tl.store(out_base + off, x_b, mask=rm[:, None], eviction_policy="evict_last")
        x = x_b.to(tl.float32)
        acc += x * x

    ac, bd = tl.split(tl.reshape(acc, (BLOCK_T, 32, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    inv = tl.rsqrt(tl.sum(((a + b) + c) + d, axis=1) * (1.0 / WIDTH) + eps)[:, None]

    if ids_ptr is not None:
        if IDS_SCALAR:
            mod = tl.load(ids_ptr).to(tl.int64)
            w_base = w_ptr + mod * WIDTH + cols[None, :]
        else:
            mod = tl.load(ids_ptr + rows, mask=rm, other=0).to(tl.int64)
            w_base = w_ptr + mod[:, None] * WIDTH + cols[None, :]
    else:
        w_base = w_ptr + cols[None, :]
    for k in tl.static_range(WIDTH // STRIDE):
        off = k * STRIDE
        y = tl.load(out_base + off, mask=rm[:, None], other=0.0).to(tl.float32) * inv
        if ids_ptr is not None and not IDS_SCALAR:
            y *= tl.load(w_base + off, mask=rm[:, None], other=0.0).to(tl.float32)
        else:
            y *= tl.load(w_base + off).to(tl.float32)
        tl.store(out_base + off, y.to(tl.bfloat16), mask=rm[:, None])


def _launch_mhc_pre_mix_or_norm(
    streams: torch.Tensor,
    pre_w: torch.Tensor,
    x_out: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_ids: torch.Tensor | None,
    norm_eps: float,
) -> None:
    tokens, num_stream, hidden = streams.shape
    if norm_weight is not None:
        if not (
            torch.version.cuda is not None
            and num_stream == 4
            and hidden == 6144
            and streams.dtype == torch.bfloat16
        ):
            raise ValueError(
                "Fused mHC pre_mix + pre_norm requires CUDA BF16 4-stream hidden=6144"
            )
        w = norm_weight.contiguous()
        ids = norm_ids.contiguous() if norm_ids is not None else None
        ids_scalar = ids is not None and ids.numel() == 1
        if ids is not None and not ids_scalar and ids.numel() != tokens:
            raise ValueError(f"Expected norm_ids length {tokens}, got {ids.numel()}")
        if _HAS_GLUON:
            _mhc_pre_mix_rms_gluon_kernel[(tokens,)](
                streams,
                pre_w,
                w,
                ids,
                x_out,
                float(norm_eps),
                CHUNK_K=8,
                NW=4,
                IDS_SCALAR=ids_scalar,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            block_t = 4
            _mhc_pre_mix_rms_triton_kernel[(triton.cdiv(tokens, block_t),)](
                streams,
                pre_w,
                w,
                ids,
                x_out,
                tokens,
                float(norm_eps),
                WIDTH=6144,
                STRIDE=128,
                BLOCK_T=block_t,
                IDS_SCALAR=ids_scalar,
                num_warps=block_t,
                enable_fp_fusion=False,
            )
        return

    _launch_pre_mix_1d(streams, pre_w, x_out)


@triton.jit(do_not_specialize=["T"])
def _mhc_post_mix_kernel(
    streams_ptr,
    y_ptr,
    add1_ptr,
    add2_ptr,
    post_ptr,
    mix_ptr,
    out_ptr,
    T,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_C: tl.constexpr,
    EVEN_C: tl.constexpr,
    HAS_ADDENDS: tl.constexpr = False,
):
    """Compute ``out[t, i, c] = (sum_j mix[t, i, j]*streams[t, j, c] + post[t, i]*y_eff[t, c]).bf16``.

    When ``HAS_ADDENDS=True``, ``y_eff = (y + (add1 + add2).to(y.dtype)).to(y.dtype)``
    matches eager ``merge_linear(routed) + (shared + specific)`` bit-for-bit without
    materializing the two intermediate ``[T, C]`` tensors.
    """
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % NUM_C
    t = pid // NUM_C
    c_base = c_tile * BLOCK_C
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = (c_base + c_offs) < C

    base_s = streams_ptr + t * (NUM_STREAM * C) + c_base
    base_o = out_ptr + t * (NUM_STREAM * C) + c_base
    base_m = mix_ptr + t * (NUM_STREAM * NUM_STREAM)
    base_p = post_ptr + t * NUM_STREAM

    if EVEN_C:
        y_val = tl.load(y_ptr + t * C + c_base + c_offs).to(tl.float32)
    else:
        y_val = tl.load(y_ptr + t * C + c_base + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )
    if HAS_ADDENDS:
        if EVEN_C:
            a1 = tl.load(add1_ptr + t * C + c_base + c_offs).to(tl.float32)
            a2 = tl.load(add2_ptr + t * C + c_base + c_offs).to(tl.float32)
        else:
            a1 = tl.load(add1_ptr + t * C + c_base + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            a2 = tl.load(add2_ptr + t * C + c_base + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
        s12 = (a1 + a2).to(y_ptr.dtype.element_ty).to(tl.float32)
        y_val = (y_val + s12).to(y_ptr.dtype.element_ty).to(tl.float32)

    if NUM_STREAM == 4:
        if EVEN_C:
            s0 = tl.load(base_s + 0 * C + c_offs).to(tl.float32)
            s1 = tl.load(base_s + 1 * C + c_offs).to(tl.float32)
            s2 = tl.load(base_s + 2 * C + c_offs).to(tl.float32)
            s3 = tl.load(base_s + 3 * C + c_offs).to(tl.float32)
        else:
            s0 = tl.load(base_s + 0 * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            s1 = tl.load(base_s + 1 * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            s2 = tl.load(base_s + 2 * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            s3 = tl.load(base_s + 3 * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            m0 = tl.load(base_m + i * 4 + 0).to(tl.float32)
            m1 = tl.load(base_m + i * 4 + 1).to(tl.float32)
            m2 = tl.load(base_m + i * 4 + 2).to(tl.float32)
            m3 = tl.load(base_m + i * 4 + 3).to(tl.float32)
            p_i = tl.load(base_p + i).to(tl.float32)
            acc = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3 + p_i * y_val
            if EVEN_C:
                tl.store(base_o + i * C + c_offs, acc.to(out_ptr.dtype.element_ty))
            else:
                tl.store(
                    base_o + i * C + c_offs,
                    acc.to(out_ptr.dtype.element_ty),
                    mask=c_mask,
                )
    else:
        for i in tl.static_range(NUM_STREAM):
            p_i = tl.load(base_p + i).to(tl.float32)
            acc = p_i * y_val
            for j in tl.static_range(NUM_STREAM):
                m_ij = tl.load(base_m + i * NUM_STREAM + j).to(tl.float32)
                if EVEN_C:
                    s_j = tl.load(base_s + j * C + c_offs).to(tl.float32)
                else:
                    s_j = tl.load(base_s + j * C + c_offs, mask=c_mask, other=0.0).to(
                        tl.float32
                    )
                acc += m_ij * s_j
            if EVEN_C:
                tl.store(base_o + i * C + c_offs, acc.to(out_ptr.dtype.element_ty))
            else:
                tl.store(
                    base_o + i * C + c_offs,
                    acc.to(out_ptr.dtype.element_ty),
                    mask=c_mask,
                )


@triton.jit(do_not_specialize=["T", "num_programs"])
def _mhc_pre_mix_rmsnorm_2pass_npu_kernel(
    streams_ptr,
    pre_ptr,
    w_ptr,
    ids_ptr,
    out_ptr,
    T,
    eps,
    num_programs,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    IDS_SCALAR: tl.constexpr,
):
    """Persistent-grid 2-pass mHC pre-mix + ModalityRMSNorm for Ascend NPU (A2 & A5)."""
    pid = tl.program_id(0).to(tl.int64)
    in_dtype = streams_ptr.dtype.element_ty
    c_step = tl.arange(0, BLOCK_C)
    t = pid
    while t < T:
        base_s = streams_ptr + t * (NUM_STREAM * C)
        base_p = pre_ptr + t * NUM_STREAM
        if NUM_STREAM == 4:
            p0 = tl.load(base_p + 0).to(tl.float32)
            p1 = tl.load(base_p + 1).to(tl.float32)
            p2 = tl.load(base_p + 2).to(tl.float32)
            p3 = tl.load(base_p + 3).to(tl.float32)

        sum_sq = 0.0
        for c_off in tl.static_range(0, C, BLOCK_C):
            c = c_off + c_step
            m = c < C
            if NUM_STREAM == 4:
                s0 = tl.load(base_s + 0 * C + c, mask=m, other=0.0).to(tl.float32)
                s1 = tl.load(base_s + 1 * C + c, mask=m, other=0.0).to(tl.float32)
                s2 = tl.load(base_s + 2 * C + c, mask=m, other=0.0).to(tl.float32)
                s3 = tl.load(base_s + 3 * C + c, mask=m, other=0.0).to(tl.float32)
                x = (p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3).to(in_dtype).to(tl.float32)
            else:
                acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                for i in tl.static_range(NUM_STREAM):
                    pi = tl.load(base_p + i).to(tl.float32)
                    si = tl.load(base_s + i * C + c, mask=m, other=0.0).to(tl.float32)
                    acc += pi * si
                x = acc.to(in_dtype).to(tl.float32)
            x = tl.where(m, x, 0.0)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq * (1.0 / C) + eps)

        if NUM_MODALITY == 1:
            w_row = w_ptr
        elif IDS_SCALAR:
            w_row = w_ptr + tl.load(ids_ptr).to(tl.int64) * C
        else:
            w_row = w_ptr + tl.load(ids_ptr + t).to(tl.int64) * C

        out_row = out_ptr + t * C
        for c_off in tl.static_range(0, C, BLOCK_C):
            c = c_off + c_step
            m = c < C
            if NUM_STREAM == 4:
                s0 = tl.load(base_s + 0 * C + c, mask=m, other=0.0).to(tl.float32)
                s1 = tl.load(base_s + 1 * C + c, mask=m, other=0.0).to(tl.float32)
                s2 = tl.load(base_s + 2 * C + c, mask=m, other=0.0).to(tl.float32)
                s3 = tl.load(base_s + 3 * C + c, mask=m, other=0.0).to(tl.float32)
                x = (p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3).to(in_dtype).to(tl.float32)
            else:
                acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                for i in tl.static_range(NUM_STREAM):
                    pi = tl.load(base_p + i).to(tl.float32)
                    si = tl.load(base_s + i * C + c, mask=m, other=0.0).to(tl.float32)
                    acc += pi * si
                x = acc.to(in_dtype).to(tl.float32)
            w = tl.load(w_row + c, mask=m, other=0.0).to(tl.float32)
            tl.store(out_row + c, ((x * rstd) * w).to(out_ptr.dtype.element_ty), mask=m)
        t += num_programs


@triton.jit(do_not_specialize=["T", "num_programs"])
def _mhc_pre_mix_npu_kernel(
    streams_ptr,
    pre_ptr,
    out_ptr,
    T,
    num_programs,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_C: tl.constexpr,
):
    """Persistent-grid mHC stream contraction for Ascend NPU."""
    pid = tl.program_id(0).to(tl.int64)
    total = T.to(tl.int64) * NUM_C
    c_step = tl.arange(0, BLOCK_C)
    idx = pid
    while idx < total:
        t = idx // NUM_C
        ci = (idx % NUM_C).to(tl.int32)
        c = ci * BLOCK_C + c_step
        m = c < C
        base_s = streams_ptr + t * (NUM_STREAM * C)
        base_p = pre_ptr + t * NUM_STREAM
        if NUM_STREAM == 4:
            p0 = tl.load(base_p + 0).to(tl.float32)
            p1 = tl.load(base_p + 1).to(tl.float32)
            p2 = tl.load(base_p + 2).to(tl.float32)
            p3 = tl.load(base_p + 3).to(tl.float32)
            s0 = tl.load(base_s + 0 * C + c, mask=m, other=0.0).to(tl.float32)
            s1 = tl.load(base_s + 1 * C + c, mask=m, other=0.0).to(tl.float32)
            s2 = tl.load(base_s + 2 * C + c, mask=m, other=0.0).to(tl.float32)
            s3 = tl.load(base_s + 3 * C + c, mask=m, other=0.0).to(tl.float32)
            acc = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
        else:
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for i in tl.static_range(NUM_STREAM):
                pi = tl.load(base_p + i).to(tl.float32)
                si = tl.load(base_s + i * C + c, mask=m, other=0.0).to(tl.float32)
                acc += pi * si
        tl.store(out_ptr + t * C + c, acc.to(out_ptr.dtype.element_ty), mask=m)
        idx += num_programs


@triton.jit(do_not_specialize=["T", "num_programs"])
def _mhc_post_mix_npu_kernel(
    streams_ptr,
    y_ptr,
    add1_ptr,
    add2_ptr,
    post_ptr,
    mix_ptr,
    out_ptr,
    T,
    num_programs,
    C: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_C: tl.constexpr,
    HAS_ADDENDS: tl.constexpr = False,
):
    """Persistent-grid mHC post-mix residual update for Ascend NPU (A2 & A5)."""
    pid = tl.program_id(0).to(tl.int64)
    total = T.to(tl.int64) * NUM_C
    c_step = tl.arange(0, BLOCK_C)
    idx = pid
    while idx < total:
        t = idx // NUM_C
        ci = (idx % NUM_C).to(tl.int32)
        c = ci * BLOCK_C + c_step
        m = c < C
        base_s = streams_ptr + t * (NUM_STREAM * C)
        base_o = out_ptr + t * (NUM_STREAM * C)
        base_m = mix_ptr + t * (NUM_STREAM * NUM_STREAM)
        base_p = post_ptr + t * NUM_STREAM

        y_val = tl.load(y_ptr + t * C + c, mask=m, other=0.0).to(tl.float32)
        if HAS_ADDENDS:
            a1 = tl.load(add1_ptr + t * C + c, mask=m, other=0.0).to(tl.float32)
            a2 = tl.load(add2_ptr + t * C + c, mask=m, other=0.0).to(tl.float32)
            s12 = (a1 + a2).to(y_ptr.dtype.element_ty).to(tl.float32)
            y_val = (y_val + s12).to(y_ptr.dtype.element_ty).to(tl.float32)

        if NUM_STREAM == 4:
            s0 = tl.load(base_s + 0 * C + c, mask=m, other=0.0).to(tl.float32)
            s1 = tl.load(base_s + 1 * C + c, mask=m, other=0.0).to(tl.float32)
            s2 = tl.load(base_s + 2 * C + c, mask=m, other=0.0).to(tl.float32)
            s3 = tl.load(base_s + 3 * C + c, mask=m, other=0.0).to(tl.float32)
            for i in tl.static_range(4):
                m0 = tl.load(base_m + i * 4 + 0).to(tl.float32)
                m1 = tl.load(base_m + i * 4 + 1).to(tl.float32)
                m2 = tl.load(base_m + i * 4 + 2).to(tl.float32)
                m3 = tl.load(base_m + i * 4 + 3).to(tl.float32)
                p_i = tl.load(base_p + i).to(tl.float32)
                acc = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3 + p_i * y_val
                tl.store(base_o + i * C + c, acc.to(out_ptr.dtype.element_ty), mask=m)
        else:
            for i in tl.static_range(NUM_STREAM):
                p_i = tl.load(base_p + i).to(tl.float32)
                acc = p_i * y_val
                for j in tl.static_range(NUM_STREAM):
                    m_ij = tl.load(base_m + i * NUM_STREAM + j).to(tl.float32)
                    s_j = tl.load(base_s + j * C + c, mask=m, other=0.0).to(tl.float32)
                    acc += m_ij * s_j
                tl.store(base_o + i * C + c, acc.to(out_ptr.dtype.element_ty), mask=m)
        idx += num_programs


def magi2_mhc_pre_mix_rmsnorm_npu(
    streams: torch.Tensor,
    pre_w: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_ids: torch.Tensor | None,
    *,
    num_modality: int = 1,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """UB-safe persistent-grid fused mHC pre-mix + ModalityRMSNorm for Ascend NPU."""
    streams = _ensure_npu_nd(streams)
    pre_w = _ensure_npu_nd(pre_w)
    norm_weight = _ensure_npu_nd(norm_weight)
    tokens, num_stream, hidden = streams.shape
    x_out = (
        out
        if out is not None
        else torch.empty((tokens, hidden), dtype=streams.dtype, device=streams.device)
    )
    if tokens == 0 or hidden == 0:
        return x_out
    if out is not None:
        if (
            not out.is_contiguous()
            or not _is_npu_nd(out)
            or out.shape != (tokens, hidden)
            or out.device != streams.device
        ):
            raise ValueError(
                f"Expected contiguous plain-ND out with shape {(tokens, hidden)} on "
                f"{streams.device}, got shape {tuple(out.shape)} on {out.device}"
            )
    if pre_w.numel() != tokens * num_stream:
        raise ValueError(
            f"Expected pre_w with {tokens * num_stream} elements, got {pre_w.numel()}"
        )
    if num_modality > 1:
        if norm_ids is None:
            raise ValueError("norm_ids is required when num_modality > 1")
        if norm_ids.numel() not in (1, tokens):
            raise ValueError(
                f"Expected norm_ids with 1 or {tokens} elements, got {norm_ids.numel()}"
            )
        norm_ids = _ensure_npu_nd(norm_ids)
        ids_scalar = norm_ids.numel() == 1
    else:
        ids_scalar = False
    block_c = 2048 if hidden >= 2048 else max(16, triton.next_power_of_2(hidden))
    dev_idx = (
        streams.device.index
        if streams.device.index is not None
        else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx) * 8, tokens, 65535)
    with torch.npu.device(dev_idx):
        _mhc_pre_mix_rmsnorm_2pass_npu_kernel[(num_programs,)](
            streams,
            pre_w,
            norm_weight,
            norm_ids if num_modality > 1 else streams,
            x_out,
            tokens,
            float(eps),
            num_programs,
            C=hidden,
            NUM_STREAM=num_stream,
            BLOCK_C=block_c,
            NUM_MODALITY=num_modality,
            IDS_SCALAR=ids_scalar,
        )
    return x_out


def _launch_pre_mix_1d(
    streams: torch.Tensor,
    pre_w: torch.Tensor,
    x_out: torch.Tensor,
) -> None:
    tokens, num_stream, hidden = streams.shape
    if tokens == 0 or hidden == 0:
        return
    if streams.device.type == "npu":
        if not _is_npu_nd(x_out):
            raise ValueError("x_out must use plain ND storage format on NPU")
        streams = _ensure_npu_nd(streams)
        pre_w = _ensure_npu_nd(pre_w)
        block_c = 2048 if hidden >= 2048 else max(16, triton.next_power_of_2(hidden))
        num_c = triton.cdiv(hidden, block_c)
        dev_idx = (
            streams.device.index
            if streams.device.index is not None
            else torch.npu.current_device()
        )
        num_programs = min(_npu_num_vectorcore(dev_idx) * 8, tokens * num_c, 65535)
        with torch.npu.device(dev_idx):
            _mhc_pre_mix_npu_kernel[(num_programs,)](
                streams,
                pre_w,
                x_out,
                tokens,
                num_programs,
                C=hidden,
                NUM_STREAM=num_stream,
                BLOCK_C=block_c,
                NUM_C=num_c,
            )
        return
    if _IS_HIP:
        if hidden >= 1024:
            block_c = 512 if tokens > 8192 else 1024
        else:
            block_c = min(1024, triton.next_power_of_2(hidden))
    else:
        block_c = 2048 if hidden >= 2048 else min(1024, triton.next_power_of_2(hidden))
    num_c = triton.cdiv(hidden, block_c)
    _mhc_pre_mix_kernel[(tokens * num_c,)](
        streams,
        pre_w,
        x_out,
        tokens,
        C=hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        NUM_C=num_c,
        EVEN_C=(hidden % block_c == 0),
        num_warps=4 if block_c >= 512 else 2,
    )


def _launch_mhc_proj(
    streams_slice: torch.Tensor,
    weight: torch.Tensor,
    part_logits_slice: torch.Tensor,
    part_sq_slice: torch.Tensor,
    out_dim: int,
    split_k: int,
    *,
    ids: torch.Tensor | None = None,
    num_modality: int = 1,
    ids_scalar: bool = False,
) -> None:
    tokens = streams_slice.shape[0]
    k_dim = weight.shape[1]
    block_n = max(16, triton.next_power_of_2(out_dim))
    if streams_slice.dtype == torch.bfloat16:
        block_m = 64 if tokens >= 64 else max(16, triton.next_power_of_2(tokens))
        block_k = 64
        kw = {"num_warps": 4, "num_stages": 2}
        if _IS_HIP:
            kw["matrix_instr_nonkdim"] = 16
        _mhc_rms_proj_splitk_bf16x3_kernel[(triton.cdiv(tokens, block_m) * split_k,)](
            streams_slice,
            weight,
            ids if num_modality > 1 else streams_slice,
            part_logits_slice,
            part_sq_slice,
            tokens,
            K=k_dim,
            OUT_DIM=out_dim,
            NUM_MODALITY=num_modality,
            IDS_SCALAR=ids_scalar,
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            EVEN_K=(k_dim % block_k == 0),
            DEFER_SQ=_IS_HIP,
            **kw,
        )
    else:
        block_m = 32 if tokens >= 32 else 16
        block_k = 64
        _mhc_rms_proj_splitk_generic_kernel[(triton.cdiv(tokens, block_m), split_k)](
            streams_slice,
            weight,
            ids if num_modality > 1 else streams_slice,
            part_logits_slice,
            part_sq_slice,
            tokens,
            k_dim,
            OUT_DIM=out_dim,
            NUM_MODALITY=num_modality,
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )


def _mix_weights(streams: torch.Tensor):
    tokens, n, _ = streams.shape
    pre = torch.empty((tokens, n), dtype=torch.bfloat16, device=streams.device)
    post = torch.empty_like(pre)
    mix = torch.empty((tokens, n, n), dtype=torch.bfloat16, device=streams.device)
    return pre, post, mix


def _empty_mix(streams: torch.Tensor):
    _, n, hidden = streams.shape
    return (
        streams.new_empty((0, hidden)),
        streams.new_empty((0, n), dtype=torch.bfloat16),
        streams.new_empty((0, n, n), dtype=torch.bfloat16),
    )


def _mhc_rms_proj_and_sinkhorn(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    modality_ids: torch.Tensor | None,
    *,
    num_modality: int,
    sinkhorn_iters: int,
    eps: float,
    sinkhorn_eps: float,
    split_k: int | None,
    modality_runs_list: list[tuple[int, int, int]] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    out_dim = num_stream * (num_stream + 2)

    if split_k is None:
        if k_dim >= 4096 and tokens >= 256:
            split_k = 16 if (_IS_HIP and streams.dtype == torch.bfloat16) else 8
        elif k_dim >= 4096:
            split_k = 4
        else:
            split_k = 1
    split_k = max(1, min(split_k, triton.cdiv(k_dim, 64)))

    part_logits = torch.empty(
        (tokens, split_k, out_dim), dtype=torch.float32, device=streams.device
    )
    part_sq = torch.empty((tokens, split_k), dtype=torch.float32, device=streams.device)

    if num_modality == 1:
        _launch_mhc_proj(streams, proj_weight, part_logits, part_sq, out_dim, split_k)
    else:
        if modality_ids is None:
            raise ValueError("modality_ids is required when num_modality > 1")
        ids = modality_ids.contiguous()
        scalar = ids.numel() == 1
        # The BF16 kernel handles scalar, sorted, and mixed IDs in one launch.
        if streams.dtype == torch.bfloat16 or (
            not scalar
            and (
                modality_runs_list is None or len(modality_runs_list) > num_modality * 2
            )
        ):
            _launch_mhc_proj(
                streams,
                proj_weight,
                part_logits,
                part_sq,
                out_dim,
                split_k,
                ids=ids,
                num_modality=num_modality,
                ids_scalar=scalar,
            )
        else:
            weights = proj_weight.view(num_modality, out_dim, k_dim)
            if scalar:
                _launch_mhc_proj(
                    streams,
                    weights[int(ids[0])].contiguous(),
                    part_logits,
                    part_sq,
                    out_dim,
                    split_k,
                )
            else:
                for start, count, mod in modality_runs_list:
                    _launch_mhc_proj(
                        streams.narrow(0, start, count),
                        weights[mod],
                        part_logits.narrow(0, start, count),
                        part_sq.narrow(0, start, count),
                        out_dim,
                        split_k,
                    )

    pre_w, post_w, mix_w = _mix_weights(streams)
    n_pad = triton.next_power_of_2(num_stream)
    block_t = 64 if n_pad <= 4 else 16
    _mhc_reduce_sinkhorn_kernel[(triton.cdiv(tokens, block_t),)](
        part_logits,
        part_sq,
        bias,
        pre_w,
        post_w,
        mix_w,
        tokens,
        k_dim,
        eps,
        sinkhorn_eps,
        sinkhorn_iters,
        NUM_STREAM=num_stream,
        N_PAD=n_pad,
        OUT_DIM=out_dim,
        SPLIT_K=split_k,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return pre_w, post_w, mix_w


def magi2_mhc_pre_mix(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    num_modality: int = 1,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    sinkhorn_eps: float = 1e-12,
    split_k: int | None = None,
    modality_runs_list: list[tuple[int, int, int]] | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_ids: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mHC pre-step: RMSNorm + FP32 modality proj + Sinkhorn + stream contraction.

    Args:
        streams: ``[T, N, C]`` BF16/FP16/FP32 contiguous residual streams.
        proj_weight: ``[num_modality * N * (N + 2), N * C]`` FP32 projection weight.
        bias: ``[N * (N + 2)]`` FP32 bias.
        modality_ids: ``[T]`` or ``[1]`` int32/int64 modality tags when ``num_modality > 1``.
        modality_runs_list: optional precomputed ``[(start, count, modality), ...]``
            contiguous runs for ``modality_ids`` (avoids rescanning on non-BF16 paths).
        norm_weight: optional branch ``Magi2ModalityRMSNorm.weight`` for 0-ULP CUDA
            fused pre_mix + pre_norm on 4-stream BF16 ``hidden=6144``.

    Returns:
        ``(x, post_w, mix_w)``:
          - ``x``: ``[T, C]`` in ``streams.dtype`` (BF16)
          - ``post_w``: ``[T, N]`` BF16 (``(2 * sigmoid(post)).bfloat16()``)
          - ``mix_w``: ``[T, N, N]`` BF16 (Sinkhorn doubly-stochastic matrix in BF16)
    """
    streams = streams.contiguous()
    proj_weight = proj_weight.contiguous()
    bias = bias.contiguous()

    tokens, num_stream, hidden = streams.shape
    if tokens == 0:
        return _empty_mix(streams)

    pre_w, post_w, mix_w = _mhc_rms_proj_and_sinkhorn(
        streams,
        proj_weight,
        bias,
        modality_ids,
        num_modality=num_modality,
        sinkhorn_iters=sinkhorn_iters,
        eps=eps,
        sinkhorn_eps=sinkhorn_eps,
        split_k=split_k,
        modality_runs_list=modality_runs_list,
    )
    x_out = torch.empty((tokens, hidden), dtype=streams.dtype, device=streams.device)
    _launch_mhc_pre_mix_or_norm(streams, pre_w, x_out, norm_weight, norm_ids, norm_eps)
    return x_out, post_w, mix_w


def magi2_mhc_pre_mix_rmsnorm(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    num_modality: int = 1,
    norm_num_modality: int = 1,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_eps: float = 1e-12,
    split_k: int | None = None,
    modality_runs_list: list[tuple[int, int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mHC pre-step + branch ``Magi2ModalityRMSNorm`` (eliminates ``x_in`` HBM traffic)."""
    streams = streams.contiguous()
    proj_weight = proj_weight.contiguous()
    bias = bias.contiguous()
    norm_weight = norm_weight.contiguous()

    tokens, num_stream, hidden = streams.shape
    if tokens == 0:
        return _empty_mix(streams)

    eff_ids = modality_ids
    if (num_modality > 1 or norm_num_modality > 1) and eff_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    if eff_ids is not None and not eff_ids.is_contiguous():
        eff_ids = eff_ids.contiguous()
    ids_scalar = eff_ids is not None and eff_ids.numel() == 1

    pre_w, post_w, mix_w = _mhc_rms_proj_and_sinkhorn(
        streams,
        proj_weight,
        bias,
        eff_ids if num_modality > 1 else None,
        num_modality=num_modality,
        sinkhorn_iters=sinkhorn_iters,
        eps=eps,
        sinkhorn_eps=sinkhorn_eps,
        split_k=split_k,
        modality_runs_list=modality_runs_list,
    )

    x_norm = torch.empty((tokens, hidden), dtype=streams.dtype, device=streams.device)
    if (
        torch.version.cuda is not None
        and num_stream == 4
        and hidden == 6144
        and streams.dtype == torch.bfloat16
    ):
        _launch_mhc_pre_mix_or_norm(
            streams,
            pre_w,
            x_norm,
            norm_weight,
            eff_ids if norm_num_modality > 1 else None,
            norm_eps,
        )
        return x_norm, post_w, mix_w
    ids_arg = eff_ids if norm_num_modality > 1 else streams
    if num_stream == 4 and hidden in (3072, 6144):
        small_block = hidden == 3072 or (_IS_HIP and tokens > 8192)
        _mhc_pre_mix_rmsnorm_chunked_kernel[(tokens,)](
            streams,
            pre_w,
            norm_weight,
            ids_arg,
            x_norm,
            tokens,
            float(norm_eps),
            C=hidden,
            BLOCK_C=1024 if small_block else 2048,
            NUM_MODALITY=norm_num_modality,
            IDS_SCALAR=ids_scalar,
            num_warps=4 if hidden == 3072 else 8,
        )
    elif hidden <= 8192:
        block_c = triton.next_power_of_2(hidden)
        _mhc_pre_mix_rmsnorm_1pass_kernel[(tokens,)](
            streams,
            pre_w,
            norm_weight,
            ids_arg,
            x_norm,
            tokens,
            float(norm_eps),
            C=hidden,
            NUM_STREAM=num_stream,
            BLOCK_C=block_c,
            NUM_MODALITY=norm_num_modality,
            IDS_SCALAR=ids_scalar,
            num_warps=8 if block_c >= 4096 else 4,
        )
    else:
        from sglang.kernels.ops.diffusion import magi2_modality_rmsnorm

        _launch_pre_mix_1d(streams, pre_w, x_norm)
        x_norm = magi2_modality_rmsnorm(
            x_norm,
            norm_weight,
            eff_ids if norm_num_modality > 1 else None,
            num_modality=norm_num_modality,
            eps=norm_eps,
            out_dtype=streams.dtype,
        )
    return x_norm, post_w, mix_w


@triton.jit(do_not_specialize=["T"])
def _mhc_sinkhorn_from_logits_kernel(
    logits_ptr,
    pre_out_ptr,
    post_out_ptr,
    mix_out_ptr,
    T,
    sinkhorn_eps,
    sinkhorn_iters,
    NUM_STREAM: tl.constexpr,
    N_PAD: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Exact row-softmax + 20-iter Sinkhorn from precomputed FP32 logits ``[T, N*(N+2)]``."""
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    t_i64 = t_offs.to(tl.int64)

    n_offs = tl.arange(0, N_PAD)
    n_mask = n_offs < NUM_STREAM

    base = t_i64[:, None] * OUT_DIM
    pre_logits = tl.load(
        logits_ptr + base + n_offs[None, :],
        mask=t_mask[:, None] & n_mask[None, :],
        other=0.0,
    )
    post_logits = tl.load(
        logits_ptr + base + NUM_STREAM + n_offs[None, :],
        mask=t_mask[:, None] & n_mask[None, :],
        other=0.0,
    )

    pre_sig = tl.fdiv(1.0, 1.0 + tl.exp(-pre_logits), ieee_rounding=True)
    post_sig = tl.fdiv(1.0, 1.0 + tl.exp(-post_logits), ieee_rounding=True)
    tl.store(
        pre_out_ptr + t_i64[:, None] * NUM_STREAM + n_offs[None, :],
        pre_sig.to(tl.bfloat16),
        mask=t_mask[:, None] & n_mask[None, :],
    )
    tl.store(
        post_out_ptr + t_i64[:, None] * NUM_STREAM + n_offs[None, :],
        (2.0 * post_sig).to(tl.bfloat16),
        mask=t_mask[:, None] & n_mask[None, :],
    )

    i_offs = tl.arange(0, N_PAD)
    j_offs = tl.arange(0, N_PAD)
    ij_mask = (i_offs[:, None] < NUM_STREAM) & (j_offs[None, :] < NUM_STREAM)
    res_col = 2 * NUM_STREAM + i_offs[:, None] * NUM_STREAM + j_offs[None, :]

    res_logits = tl.load(
        logits_ptr + t_i64[:, None, None] * OUT_DIM + res_col[None, :, :],
        mask=t_mask[:, None, None] & ij_mask[None, :, :],
        other=float("-inf"),
    )
    _store_sinkhorn(
        res_logits,
        mix_out_ptr,
        t_i64,
        t_mask,
        ij_mask,
        sinkhorn_eps,
        sinkhorn_iters,
        NUM_STREAM,
        N_PAD,
    )


@triton.jit
def _sum_four(x, BLOCK: tl.constexpr, ROW: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BLOCK, 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    # CUDA torch.sum reduces the contiguous dimension by warp shuffle.
    # For the strided dimension each lane accumulates the four rows in order.
    if ROW:
        return (a + c) + (b + d)
    return ((a + b) + c) + d


@triton.jit
def _sinkhorn_four_from_logits_cuda(
    logits_ptr,
    pre_ptr,
    post_ptr,
    mix_ptr,
    tokens,
    eps,
    iters,
    BLOCK: tl.constexpr,
):
    """Fused 0-ULP CUDA sigmoid + row-softmax + 20-iter 4-stream Sinkhorn."""
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tm = t < tokens
    n = tl.arange(0, 4)
    base = t[:, None] * 24
    pre_l = tl.load(logits_ptr + base + n[None, :], mask=tm[:, None], other=0.0)
    post_l = tl.load(logits_ptr + base + 4 + n[None, :], mask=tm[:, None], other=0.0)
    one4 = tl.full((BLOCK, 4), 1.0, tl.float32)
    pre_s = tl.div_rn(one4, one4 + libdevice.exp(-pre_l))
    post_s = 2.0 * tl.div_rn(one4, one4 + libdevice.exp(-post_l))
    tl.store(
        pre_ptr + t[:, None] * 4 + n[None, :],
        pre_s.to(tl.bfloat16),
        mask=tm[:, None],
    )
    tl.store(
        post_ptr + t[:, None] * 4 + n[None, :],
        post_s.to(tl.bfloat16),
        mask=tm[:, None],
    )

    k16 = tl.arange(0, 16)
    res = tl.reshape(
        tl.load(logits_ptr + base + 8 + k16[None, :], mask=tm[:, None], other=0.0),
        (BLOCK, 4, 4),
    )
    rmax = tl.max(res, axis=2)
    ex = libdevice.exp(res - rmax[:, :, None])
    rsum = _sum_four(ex, BLOCK, True)
    mix = tl.div_rn(ex, tl.broadcast_to(rsum[:, :, None], BLOCK, 4, 4)) + eps
    for _ in range(iters):
        cols = _sum_four(tl.permute(mix, (0, 2, 1)), BLOCK, False) + eps
        mix = tl.div_rn(mix, tl.broadcast_to(cols[:, None, :], BLOCK, 4, 4))
        rows = _sum_four(mix, BLOCK, True) + eps
        mix = tl.div_rn(mix, tl.broadcast_to(rows[:, :, None], BLOCK, 4, 4))
    tl.store(
        mix_ptr + t[:, None] * 16 + k16[None, :],
        tl.reshape(mix, (BLOCK, 16)).to(tl.bfloat16),
        mask=tm[:, None],
    )


def magi2_mhc_sinkhorn_pre_mix(
    streams: torch.Tensor,
    logits: torch.Tensor,
    *,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-12,
    norm_weight: torch.Tensor | None = None,
    norm_ids: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 20-iter row-softmax Sinkhorn + ``pre`` stream contraction from FP32 ``logits``."""
    streams = streams.contiguous()
    logits = logits.contiguous()

    tokens, num_stream, hidden = streams.shape
    out_dim = num_stream * (num_stream + 2)
    if tokens == 0:
        return _empty_mix(streams)

    pre_w, post_w, mix_w = _mix_weights(streams)
    if torch.version.cuda is not None and num_stream == 4:
        _sinkhorn_four_from_logits_cuda[(triton.cdiv(tokens, 64),)](
            logits,
            pre_w,
            post_w,
            mix_w,
            tokens,
            sinkhorn_eps,
            sinkhorn_iters,
            BLOCK=64,
            enable_fp_fusion=False,
        )
    else:
        n_pad = triton.next_power_of_2(num_stream)
        block_t = 64 if n_pad <= 4 else 16
        _mhc_sinkhorn_from_logits_kernel[(triton.cdiv(tokens, block_t),)](
            logits,
            pre_w,
            post_w,
            mix_w,
            tokens,
            sinkhorn_eps,
            sinkhorn_iters,
            NUM_STREAM=num_stream,
            N_PAD=n_pad,
            OUT_DIM=out_dim,
            BLOCK_T=block_t,
            num_warps=4,
            enable_fp_fusion=False,
        )

    x_out = torch.empty((tokens, hidden), dtype=streams.dtype, device=streams.device)
    _launch_mhc_pre_mix_or_norm(streams, pre_w, x_out, norm_weight, norm_ids, norm_eps)
    return x_out, post_w, mix_w


def magi2_mhc_post_mix(
    streams: torch.Tensor,
    y: torch.Tensor,
    post_w: torch.Tensor,
    mix_w: torch.Tensor,
    *,
    inplace: bool = False,
    add1: torch.Tensor | None = None,
    add2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused mHC output update: ``(mix_w @ streams + post_w * y_eff).to(streams.dtype)``.

    When optional ``add1`` and ``add2`` are provided, ``y_eff`` is computed in
    registers as ``y + (add1 + add2)`` with exact ``y.dtype`` rounding, avoiding
    two standalone ``[T, C]`` elementwise residual-add roundtrips in MoE layers.
    """
    # Each program owns a disjoint (token, channel tile). Only the four-stream
    # specialization loads every input stream before its first store.
    if inplace and (streams.shape[1] != 4 or not streams.is_contiguous()):
        raise ValueError("In-place mHC requires four contiguous streams")
    if (add1 is None) != (add2 is None):
        raise ValueError("add1 and add2 must both be provided or both be None")
    has_addends = add1 is not None and add2 is not None
    streams = streams.contiguous()
    y = y.contiguous()
    if has_addends:
        if (
            add1.shape != y.shape
            or add2.shape != y.shape
            or add1.dtype != y.dtype
            or add2.dtype != y.dtype
        ):
            raise ValueError("add1 and add2 must match y shape and dtype")
        add1 = add1.contiguous()
        add2 = add2.contiguous()
    post_w = post_w.contiguous()
    mix_w = mix_w.contiguous()

    tokens, num_stream, hidden = streams.shape
    if streams.device.type == "npu":
        if inplace and not _is_npu_nd(streams):
            raise ValueError(
                "In-place mHC on NPU requires plain ND storage format (ACL_FORMAT_ND)"
            )
        streams_nd = _ensure_npu_nd(streams)
        y = _ensure_npu_nd(y)
        post_w = _ensure_npu_nd(post_w)
        mix_w = _ensure_npu_nd(mix_w)
        if has_addends:
            add1 = _ensure_npu_nd(add1)
            add2 = _ensure_npu_nd(add2)
        launch_out = (
            streams_nd
            if inplace
            else torch.empty(streams.shape, dtype=streams.dtype, device=streams.device)
        )
        if tokens == 0 or hidden == 0:
            return launch_out
        block_c = 2048 if hidden >= 2048 else max(16, triton.next_power_of_2(hidden))
        num_c = triton.cdiv(hidden, block_c)
        dev_idx = (
            streams.device.index
            if streams.device.index is not None
            else torch.npu.current_device()
        )
        num_programs = min(_npu_num_vectorcore(dev_idx) * 8, tokens * num_c, 65535)
        with torch.npu.device(dev_idx):
            _mhc_post_mix_npu_kernel[(num_programs,)](
                streams_nd,
                y,
                add1 if has_addends else y,
                add2 if has_addends else y,
                post_w,
                mix_w,
                launch_out,
                tokens,
                num_programs,
                C=hidden,
                NUM_STREAM=num_stream,
                BLOCK_C=block_c,
                NUM_C=num_c,
                HAS_ADDENDS=has_addends,
            )
        return launch_out

    out = streams if inplace else torch.empty_like(streams)
    if tokens == 0 or hidden == 0:
        return out

    if _IS_HIP:
        if hidden >= 2048 and tokens <= 8192:
            block_c = 2048
        elif hidden >= 1024:
            block_c = 1024
        else:
            block_c = min(1024, triton.next_power_of_2(hidden))
    elif torch.version.cuda is not None and hidden >= 1024:
        block_c = 1024
    else:
        block_c = 2048 if hidden >= 2048 else min(1024, triton.next_power_of_2(hidden))
    num_c = triton.cdiv(hidden, block_c)
    _mhc_post_mix_kernel[(tokens * num_c,)](
        streams,
        y,
        add1 if has_addends else y,
        add2 if has_addends else y,
        post_w,
        mix_w,
        out,
        tokens,
        C=hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        NUM_C=num_c,
        EVEN_C=(hidden % block_c == 0),
        HAS_ADDENDS=has_addends,
        num_warps=4 if block_c >= 512 else 2,
    )
    return out


def magi2_unmerge_perm_head_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor | None = None,
    *,
    apply_sigmoid: bool = False,
) -> torch.Tensor:
    """Fused Ulysses head-unmerge + row ``perm`` gather + FP32 per-head gating.

    Args:
        x: ``[W, S, H_local, D]`` BF16/FP16 attention output (where ``W == 1`` for
            single-GPU and ``W == ulysses_world_size`` directly from ``all_to_all_single``).
        gate: ``[S, W * H_local]`` FP32 post-sigmoid gate values (or raw gate logits
            when ``apply_sigmoid=True``).
        perm: optional ``[S]`` int32/int64 permutation selecting source rows ``x[:, perm[t]]``.
        apply_sigmoid: if True, compute bit-exact FP32 ``sigmoid(gate)`` inside the kernel.

    Returns:
        Contiguous ``[S, W * H_local * D]`` tensor in ``x.dtype``.
    """
    from sglang.kernels.ops.diffusion.rope.magi2_unmerge_gate_triton import (
        _unmerge_perm_head_gate,
    )

    return _unmerge_perm_head_gate(
        x, gate, perm, apply_sigmoid=apply_sigmoid, swap_grid=False
    )


__all__ = [
    "magi2_mhc_post_mix",
    "magi2_mhc_pre_mix",
    "magi2_mhc_pre_mix_rmsnorm",
    "magi2_mhc_pre_mix_rmsnorm_npu",
    "magi2_mhc_sinkhorn_pre_mix",
    "magi2_unmerge_perm_head_gate",
]
