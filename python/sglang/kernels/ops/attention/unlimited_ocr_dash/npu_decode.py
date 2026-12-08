"""Ascend decode attend for DASH.

One program per (request, KV head) streams the selected pages with the vector
cores: a page is a contiguous 32x128 tile, the query is a single row, so the
score is a multiply-reduce rather than a cube matmul, and the local window is
folded into the same online-softmax accumulator. No split-K and no transposed
gather: both pay the cube/transpose cost that this shape cannot amortise.

Coverage: NPU, ``decode_query_len == 1``, one query head per KV head
(``Hq == H``), head_dim a power of two, block size 32, router indices shared
across heads (stride 0). Anything else falls back to the torch reference.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _dash_dec_npu_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    t_ptr,
    b_ptr,
    o_ptr,
    bt_ptr,
    seq_ptr,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt,
    stride_tt,
    stride_btk,
    stride_bn,
    stride_bk,
    D: tl.constexpr,
    BK: tl.constexpr,
    TOPK: tl.constexpr,
    LB: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    seq_len = tl.load(seq_ptr + row)
    q_pos = seq_len - 1
    local_start = tl.maximum(0, q_pos - LB * BK + 1)
    od = tl.arange(0, D)
    ok = tl.arange(0, BK)
    q = tl.load(
        q_ptr + row * stride_qn + head * stride_qh + od * stride_qd
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for slot in tl.static_range(TOPK):
        blk = tl.load(t_ptr + row * stride_tt + slot * stride_btk).to(tl.int32)
        # -1 padding: resolve page 0 and let the mask drop every lane; reading a
        # sorted-out page id would be a wild GM address on Ascend.
        blk_safe = tl.maximum(blk, 0)
        page = tl.load(bt_ptr + row * stride_bt + blk_safe).to(tl.int64)
        pos = blk_safe * BK + ok
        mask = (blk >= 0) & (pos < seq_len) & (pos < local_start)
        k = tl.load(
            k_ptr
            + page * stride_kp
            + ok[:, None] * stride_kn
            + head * stride_kh
            + od[None, :] * stride_kd,
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(q[None, :] * k, axis=1) * sm_scale
        if HAS_BIAS:
            qk += tl.load(b_ptr + row * stride_bn + slot * stride_bk).to(tl.float32)
        # Finite sentinel instead of -inf: a fully masked first page would make
        # exp(-inf - -inf) NaN and poison every later page of the row.
        qk = tl.where(mask, qk, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.where(qk > -1.0e29, tl.exp(qk - m_new), 0.0)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(
            v_ptr
            + page * stride_kp
            + ok[:, None] * stride_kn
            + head * stride_kh
            + od[None, :] * stride_kd,
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # The local window is the last LB+1 logical blocks, masked to the trailing
    # 128 tokens; it shares the accumulator with the remote slots.
    for step in tl.static_range(LB + 1):
        blk = q_pos // BK - step
        blk_safe = tl.maximum(blk, 0)
        page = tl.load(bt_ptr + row * stride_bt + blk_safe).to(tl.int64)
        pos = blk_safe * BK + ok
        mask = (
            (blk >= 0)
            & (pos >= local_start)
            & (pos <= q_pos)
            & (pos < seq_len)
        )
        k = tl.load(
            k_ptr
            + page * stride_kp
            + ok[:, None] * stride_kn
            + head * stride_kh
            + od[None, :] * stride_kd,
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(q[None, :] * k, axis=1) * sm_scale
        qk = tl.where(mask, qk, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.where(qk > -1.0e29, tl.exp(qk - m_new), 0.0)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(
            v_ptr
            + page * stride_kp
            + ok[:, None] * stride_kn
            + head * stride_kh
            + od[None, :] * stride_kd,
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # Partial rows carry seq_len 1, so the local block always supplies one key.
    acc = acc / tl.maximum(l_i, 1.0)
    tl.store(
        o_ptr + row * stride_on + head * stride_oh + od * stride_od,
        acc.to(o_ptr.dtype.element_ty),
    )


def dash_sparse_attn_decode_npu(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads: int,
    sm_scale: float,
    output,
    decode_query_len: int,
    local_blocks: int,
    sparse_block_size: int,
    real_topk: int | None = None,
) -> bool:
    """Launch the vector-core decode attend; False when the shape is unsupported."""
    if decode_query_len != 1 or topk_idx.stride(0) != 0:
        return False
    total_q, num_heads, head_dim = q.shape
    if num_heads != num_kv_heads:
        return False
    if head_dim & (head_dim - 1) or head_dim < 32 or head_dim > 256:
        return False
    if sparse_block_size != 32:
        return False
    if blk_bias is not None and blk_bias.stride(0) != 0:
        return False
    if topk_idx.stride(-1) != 1 or (blk_bias is not None and blk_bias.stride(-1) != 1):
        return False
    if block_table.stride(-1) != 1:
        return False

    n_slots = topk_idx.shape[-1]
    if real_topk is not None:
        n_slots = min(n_slots, int(real_topk))
    has_bias = blk_bias is not None
    bias = blk_bias if has_bias else topk_idx

    _dash_dec_npu_kernel[(total_q, num_kv_heads)](
        q,
        k_cache,
        v_cache,
        topk_idx,
        bias,
        output,
        block_table,
        seq_lens,
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        bias.stride(1),
        bias.stride(2),
        D=head_dim,
        BK=sparse_block_size,
        TOPK=n_slots,
        LB=local_blocks,
        HAS_BIAS=has_bias,
    )
    return True
