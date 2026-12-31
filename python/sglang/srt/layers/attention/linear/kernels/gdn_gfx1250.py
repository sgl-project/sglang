"""GDN chunked prefill on gfx1250: the extend batches Gfx1250GDNKernel._fused_supported
accepts run a chain of four kernels, every other call the Triton extend.

1. the gates from the a / b columns of the input projection and their chunk-local
   cumsum (gdn_gate_cumsum);
2. the l2norm of q and k, read from the qkv split's views, and each chunk's gated
   causal q k^T (qk_l2norm_gated_qk);
3. kkt, the (I + A)^{-1} solve and w / u in one kernel (chunk_gdn_kkt_w_u), so A is never
   written;
4. the h recurrence and the output in one Gluon kernel (gdn_gfx1250_gluon.chunk_gdn_h_o):
   h and v_new stay on chip, h is written only for radix tracking, o goes to the
   caller's buffer.
Longer batches (_SPLIT_MIN_CHUNKS) run steps 2 and 4 as l2norm_fwd, chunk_delta_h_gfx1250
and chunk_o_gfx1250 where three value heads share a key head, and step 3 as chunk_fwd_gfx1250
and wy_fast_gfx1250. A captured prefill graph (gdn_prefill_graph.py) holds the split steps
at every length.

The steps are bitwise equal to fused_gdn_gating + chunk_local_cumsum, l2norm_fwd,
chunk_gated_delta_rule_fwd_intra, and chunk_gated_delta_rule_fwd_h + chunk_fwd_kernel_o.
"""

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import _MERGE_DOT_PRECISION as _PREC
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.index import (
    chunk_tables_from_lens,
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.op import safe_exp
from sglang.kernels.ops.attention.fla.utils import gfx1250_kernels, has_packed_slots
from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
    _gdn_gating_values,
    fused_gdn_gating,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

CHUNK_SIZE = 64
# From this many chunks on the steps run as more, faster kernels. Below it launching a layer
# takes the host longer than its kernels take the GPU, so fewer launches win. Measured on
# MI455X with 36 layers: even at 64 chunks, split faster at 96; the value lies between.
_SPLIT_MIN_CHUNKS = 80
# From this many chunks on a captured graph holds the state recurrence twice, once for a
# batch of one sequence: with its own ring it is faster, which pays the
# launch that finds nothing to do from here on.
_SINGLE_SEQUENCE_MIN_CHUNKS = 64


@triton.jit
def gdn_gate_cumsum_kernel(
    a,
    b,
    A_log,
    dt_bias,
    g,
    beta,
    cu_seqlens,
    chunk_indices,
    stride_a,
    stride_b,
    H: tl.constexpr,
    BT: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    # fused_gdn_gating's g and beta for one chunk and head, then
    # chunk_local_cumsum_scalar_kernel's cumsum of g (same block and warps).
    i_t, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    b_a = tl.load(a + (bos + o_t) * stride_a + i_h, mask=m_t, other=0.0)
    b_b = tl.load(b + (bos + o_t) * stride_b + i_h, mask=m_t, other=0.0)
    b_g, b_beta = _gdn_gating_values(
        tl.load(A_log + i_h), b_a, b_b, tl.load(dt_bias + i_h), SOFTPLUS_BETA, THRESHOLD
    )
    p_o = bos * H + i_h + o_t * H
    tl.store(beta + p_o, b_beta.to(b.dtype.element_ty), mask=m_t)
    b_g = tl.where(m_t, b_g.to(g.dtype.element_ty), 0.0)
    tl.store(g + p_o, tl.cumsum(b_g, axis=0), mask=m_t)


def gdn_gate_cumsum(A_log, a, b, dt_bias, cu_seqlens, chunk_indices):
    """(chunk_local_cumsum(g), beta) for (g, beta) = fused_gdn_gating(A_log, a, b, dt_bias)."""
    T, H = a.shape
    g = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    beta = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    gdn_gate_cumsum_kernel[(len(chunk_indices), H)](
        a,
        b,
        A_log,
        dt_bias,
        g,
        beta,
        cu_seqlens,
        chunk_indices,
        a.stride(0),
        b.stride(0),
        H=H,
        BT=CHUNK_SIZE,
        SOFTPLUS_BETA=1.0,
        THRESHOLD=20.0,
        num_warps=8,
        num_stages=3,
    )
    return g, beta


@triton.jit
def qk_l2norm_gated_qk_kernel(
    q,
    k,
    q_out,
    k_out,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    stride_q,
    stride_k,
    eps,
    H: tl.constexpr,
    HG: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    # l2norm_fwd_kernel's full-row expressions for the rows of one chunk and key head,
    # then chunk_fwd_kernel_o's gated causal q k^T on the rounded results (the operands
    # it would load) for each value head of the key head.
    i_t, i_hg = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int64),
        tl.load(cu_seqlens + i_n + 1).to(tl.int64),
    )
    T = eos - bos
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = tl.arange(0, K)
    o_i = tl.arange(0, BT)
    m_x = m_t[:, None] & (o_k[None, :] < K)
    p_y = ((bos + o_t) * HG + i_hg)[:, None] * K + o_k[None, :]
    b_xq = tl.load(
        q + (bos + o_t)[:, None] * stride_q + i_hg * K + o_k[None, :],
        mask=m_x,
        other=0.0,
    )
    b_xk = tl.load(
        k + (bos + o_t)[:, None] * stride_k + i_hg * K + o_k[None, :],
        mask=m_x,
        other=0.0,
    )
    b_x = b_xq.to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_q = (b_x / tl.sqrt(b_var + eps)[:, None]).to(q_out.dtype.element_ty)
    b_x = b_xk.to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_k = (b_x / tl.sqrt(b_var + eps)[:, None]).to(k_out.dtype.element_ty)
    tl.store(q_out + p_y, b_q, mask=m_x)
    tl.store(k_out + p_y, b_k, mask=m_x)

    b_A0 = tl.zeros([BT, BT], dtype=tl.float32)
    b_A0 += tl.dot(b_q, tl.trans(b_k))
    for j in tl.static_range(H // HG):
        i_h = i_hg * (H // HG) + j
        b_g = tl.load(g + bos * H + i_h + o_t * H, mask=m_t, other=0.0)
        b_A = b_A0 * safe_exp(b_g[:, None] - b_g[None, :])
        b_A = tl.where(o_i[:, None] >= o_i[None, :], b_A, 0)
        p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_i[None, :]
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_t[:, None])


def qk_l2norm_gated_qk(q, k, g, cu_seqlens, chunk_indices, eps: float = 1e-6):
    """(l2norm_fwd(q), l2norm_fwd(k), gated causal q k^T of those) for [1, T, HG, K]
    q / k views with a token stride and the chunk-local cumsum g [1, T, H]. 16 warps:
    the program is latency bound (16000 tokens: 4 warps 85 us, 8 warps 78, 16 warps 74)."""
    _, T, HG, K = q.shape
    H = g.shape[-1]
    q_out = q.new_empty(q.shape)
    k_out = k.new_empty(k.shape)
    A = q.new_empty(1, T, H, CHUNK_SIZE)
    qk_l2norm_gated_qk_kernel[(len(chunk_indices), HG)](
        q,
        k,
        q_out,
        k_out,
        g,
        A,
        cu_seqlens,
        chunk_indices,
        q.stride(1),
        k.stride(1),
        eps,
        H=H,
        HG=HG,
        K=K,
        BT=CHUNK_SIZE,
        num_warps=16,
        num_stages=1,
    )
    return q_out, k_out, A


@triton.jit
def _cat_cols(a, b, M: tl.constexpr, N: tl.constexpr):
    # [M, N], [M, N] -> [M, 2N] = [a | b]
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (M, 2 * N))


@triton.jit
def _cat_rows(a, b, M: tl.constexpr, N: tl.constexpr):
    # [M, N], [M, N] -> [2M, N] = [a; b]
    return tl.reshape(tl.permute(tl.join(a, b), (2, 0, 1)), (2 * M, N))


@triton.jit
def _cat_row4(a0, a1, a2, a3, BC: tl.constexpr):
    return _cat_cols(_cat_cols(a0, a1, BC, BC), _cat_cols(a2, a3, BC, BC), BC, 2 * BC)


@triton.jit
def chunk_gdn_kkt_w_u_kernel(
    k,
    v,
    g,
    beta,
    w,
    u,
    cu_seqlens,
    chunk_indices,
    stride_v,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BW: tl.constexpr,
):
    """chunk_gated_delta_rule_fwd_kkt_solve_kernel and recompute_w_u_fwd_kernel for one
    (value head, chunk), heads fastest across the grid: each part is the stock kernels'
    code, and (I + A)^{-1} goes from the solve to the w / u products in registers as the
    bf16 tile recompute_w_u would load. BW: w / u column block (each dot still reduces
    over the chunk's BT rows)."""
    tl.static_assert(BT == 4 * BC)
    i_h, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T

    # kkt_solve steps 1-3: beta * K K^T gated, in 16 x 16 blocks
    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC
    k += (bos * Hg + i_h // (H // Hg)) * K
    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    p_b = beta + bos * H + i_h + (i_tc0 + o_i) * H
    b_b0 = tl.load(p_b, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(p_b + BC * H, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(p_b + 2 * BC * H, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(p_b + 3 * BC * H, mask=m_tc3, other=0.0).to(tl.float32)
    p_g = g + bos * H + i_h + (i_tc0 + o_i) * H
    b_g0 = tl.load(p_g, mask=m_tc0, other=0.0).to(tl.float32)
    b_g1 = tl.load(p_g + BC * H, mask=m_tc1, other=0.0).to(tl.float32)
    b_g2 = tl.load(p_g + 2 * BC * H, mask=m_tc2, other=0.0).to(tl.float32)
    b_g3 = tl.load(p_g + 3 * BC * H, mask=m_tc3, other=0.0).to(tl.float32)

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A33 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_k0 = k + (i_tc0 + o_i)[:, None] * (Hg * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & m_k[None, :], other=0.0)
        b_A00 += tl.dot(b_k0, tl.trans(b_k0))
        if i_tc1 < T:
            p_k1 = k + (i_tc1 + o_i)[:, None] * (Hg * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & m_k[None, :], other=0.0)
            b_A11 += tl.dot(b_k1, tl.trans(b_k1))
            b_A10 += tl.dot(b_k1, tl.trans(b_k0))
            if i_tc2 < T:
                p_k2 = k + (i_tc2 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & m_k[None, :], other=0.0)
                b_A22 += tl.dot(b_k2, tl.trans(b_k2))
                b_A20 += tl.dot(b_k2, tl.trans(b_k0))
                b_A21 += tl.dot(b_k2, tl.trans(b_k1))
                if i_tc3 < T:
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                    b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & m_k[None, :], other=0.0)
                    b_A33 += tl.dot(b_k3, tl.trans(b_k3))
                    b_A30 += tl.dot(b_k3, tl.trans(b_k0))
                    b_A31 += tl.dot(b_k3, tl.trans(b_k1))
                    b_A32 += tl.dot(b_k3, tl.trans(b_k2))

    b_A00 *= safe_exp(b_g0[:, None] - b_g0[None, :])
    b_A11 *= safe_exp(b_g1[:, None] - b_g1[None, :])
    b_A22 *= safe_exp(b_g2[:, None] - b_g2[None, :])
    b_A33 *= safe_exp(b_g3[:, None] - b_g3[None, :])
    b_A10 *= safe_exp(b_g1[:, None] - b_g0[None, :])
    b_A20 *= safe_exp(b_g2[:, None] - b_g0[None, :])
    b_A21 *= safe_exp(b_g2[:, None] - b_g1[None, :])
    b_A30 *= safe_exp(b_g3[:, None] - b_g0[None, :])
    b_A31 *= safe_exp(b_g3[:, None] - b_g1[None, :])
    b_A32 *= safe_exp(b_g3[:, None] - b_g2[None, :])

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    b_A00 = (
        tl.where(m_d & (m_tc0[:, None] & m_tc0[None, :]), b_A00, 0.0) * b_b0[:, None]
    )
    b_A11 = (
        tl.where(m_d & (m_tc1[:, None] & m_tc1[None, :]), b_A11, 0.0) * b_b1[:, None]
    )
    b_A22 = (
        tl.where(m_d & (m_tc2[:, None] & m_tc2[None, :]), b_A22, 0.0) * b_b2[:, None]
    )
    b_A33 = (
        tl.where(m_d & (m_tc3[:, None] & m_tc3[None, :]), b_A33, 0.0) * b_b3[:, None]
    )
    b_A10 = b_A10 * b_b1[:, None]
    b_A20 = b_A20 * b_b2[:, None]
    b_A21 = b_A21 * b_b2[:, None]
    b_A30 = b_A30 * b_b3[:, None]
    b_A31 = b_A31 * b_b3[:, None]
    b_A32 = b_A32 * b_b3[:, None]

    # kkt_solve step 4: the diagonal blocks' inverses by forward substitution, then the
    # block merge
    b_Ai00 = -b_A00
    b_Ai11 = -b_A11
    b_Ai22 = -b_A22
    b_Ai33 = -b_A33
    for i in range(2, min(BC, T - i_tc0)):
        b_a00 = tl.sum(tl.where((o_i == i)[:, None], -b_A00, 0.0), 0)
        b_a00 = tl.where(o_i < i, b_a00, 0.0)
        b_a00 = b_a00 + tl.sum(b_a00[:, None] * b_Ai00, 0)
        b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
    for i in range(2, min(BC, T - i_tc1)):
        b_a11 = tl.sum(tl.where((o_i == i)[:, None], -b_A11, 0.0), 0)
        b_a11 = tl.where(o_i < i, b_a11, 0.0)
        b_a11 = b_a11 + tl.sum(b_a11[:, None] * b_Ai11, 0)
        b_Ai11 = tl.where((o_i == i)[:, None], b_a11, b_Ai11)
    for i in range(2, min(BC, T - i_tc2)):
        b_a22 = tl.sum(tl.where((o_i == i)[:, None], -b_A22, 0.0), 0)
        b_a22 = tl.where(o_i < i, b_a22, 0.0)
        b_a22 = b_a22 + tl.sum(b_a22[:, None] * b_Ai22, 0)
        b_Ai22 = tl.where((o_i == i)[:, None], b_a22, b_Ai22)
    for i in range(2, min(BC, T - i_tc3)):
        b_a33 = tl.sum(tl.where((o_i == i)[:, None], -b_A33, 0.0), 0)
        b_a33 = tl.where(o_i < i, b_a33, 0.0)
        b_a33 = b_a33 + tl.sum(b_a33[:, None] * b_Ai33, 0)
        b_Ai33 = tl.where((o_i == i)[:, None], b_a33, b_Ai33)
    b_Ai00 += m_I
    b_Ai11 += m_I
    b_Ai22 += m_I
    b_Ai33 += m_I
    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_A10, input_precision=_PREC), b_Ai00, input_precision=_PREC
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_A21, input_precision=_PREC), b_Ai11, input_precision=_PREC
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_A32, input_precision=_PREC), b_Ai22, input_precision=_PREC
    )
    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_A20, b_Ai00, input_precision=_PREC)
        + tl.dot(b_A21, b_Ai10, input_precision=_PREC),
        input_precision=_PREC,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_A31, b_Ai11, input_precision=_PREC)
        + tl.dot(b_A32, b_Ai21, input_precision=_PREC),
        input_precision=_PREC,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_A30, b_Ai00, input_precision=_PREC)
        + tl.dot(b_A31, b_Ai10, input_precision=_PREC)
        + tl.dot(b_A32, b_Ai20, input_precision=_PREC),
        input_precision=_PREC,
    )

    # The [BT, BT] tile recompute_w_u_fwd_kernel loads: kkt_solve's stores rounded to k's
    # dtype, zero where it writes nothing.
    dt = k.dtype.element_ty
    b_z = tl.zeros([BC, BC], dtype=dt)
    b_A = _cat_rows(
        _cat_rows(
            _cat_row4(b_Ai00.to(dt), b_z, b_z, b_z, BC),
            _cat_row4(b_Ai10.to(dt), b_Ai11.to(dt), b_z, b_z, BC),
            BC,
            BT,
        ),
        _cat_rows(
            _cat_row4(b_Ai20.to(dt), b_Ai21.to(dt), b_Ai22.to(dt), b_z, BC),
            _cat_row4(b_Ai30.to(dt), b_Ai31.to(dt), b_Ai32.to(dt), b_Ai33.to(dt), BC),
            BC,
            BT,
        ),
        2 * BC,
        BT,
    )
    b_A = tl.where(m_t[:, None], b_A, 0.0).to(dt)

    # recompute_w_u_fwd_kernel (BK = BV = BW)
    b_beta = tl.load(beta + bos * H + i_h + o_t * H, mask=m_t, other=0.0)
    b_g = tl.exp(tl.load(g + bos * H + i_h + o_t * H, mask=m_t, other=0.0))
    for i_v in range(tl.cdiv(V, BW)):
        o_v = i_v * BW + tl.arange(0, BW)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos + o_t)[:, None] * stride_v + i_h * V + o_v[None, :]
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)
    for i_k in range(tl.cdiv(K, BW)):
        o_k = i_k * BW + tl.arange(0, BW)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + o_t[:, None] * (Hg * K) + o_k[None, :]
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def chunk_gdn_kkt_w_u(k, v, g, beta, cu_seqlens, chunk_indices):
    """w, u of chunk_gated_delta_rule_fwd_intra for contiguous [1, T, Hg, K] k and a
    [1, T, H, V] v with any token stride, head stride V and unit inner stride. 1 warp,
    2 stages, BW 32: with more warps the solve's 16 x 16 row reductions cross warps
    (16000 tokens: 153 us vs 166-215 for 1 / 2 stages and BW 16 / 64, 188 at 2 warps)."""
    _, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    w = k.new_empty(1, T, H, K)
    u = v.new_empty(1, T, H, V)
    chunk_gdn_kkt_w_u_kernel[(H, len(chunk_indices))](
        k,
        v,
        g,
        beta,
        w,
        u,
        cu_seqlens,
        chunk_indices,
        v.stride(1),
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=CHUNK_SIZE,
        BC=16,
        BK=64,
        BW=32,
        num_warps=1,
        num_stages=2,
    )
    return w, u


@triton.jit
def zero_tail_rows_kernel(
    x,
    first_row,
    num_rows,
    width,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lo, column = tl.program_id(0) * ROWS, tl.program_id(1) * BLOCK
    first = tl.load(first_row).to(tl.int32)
    hi = tl.minimum(lo + ROWS, num_rows)
    offsets = column + tl.arange(0, BLOCK)
    for row in range(tl.maximum(lo, first), hi):
        tl.store(x + row.to(tl.int64) * width + offsets, 0.0, mask=offsets < width)


def zero_tail_rows(x: torch.Tensor, first_row: torch.Tensor) -> None:
    """x[:, first_row:] = 0 for a contiguous [1, T, ...] x and a one-element device
    first_row, so that a captured graph follows the batch it replays."""
    num_rows, width = x.shape[1], x[0, 0].numel()
    rows, block = 16, 1024
    zero_tail_rows_kernel[(triton.cdiv(num_rows, rows), triton.cdiv(width, block))](
        x, first_row, num_rows, width, ROWS=rows, BLOCK=block, num_warps=4
    )


def _captured_recurrence(
    k,
    w,
    u,
    g,
    *,
    initial_state,
    initial_state_indices,
    cu_seqlens,
    cu_seqlens_by_count,
    num_chunks,
    chunk_offsets,
    inplace_update,
):
    """h of chunk_gated_delta_rule_fwd_h with padded tables, the new values written over
    u. ``cu_seqlens_by_count``: GDNPrefillGraphMetadata's (cu_single, cu_several)."""
    kernel = gfx1250_kernels("chunk_delta_h_gfx1250")
    H, V, K = u.shape[2], u.shape[3], k.shape[3]
    h = k.new_empty(1, num_chunks, H, V, K)
    launches = [(cu_seqlens, True)]
    if cu_seqlens_by_count is not None and num_chunks >= _SINGLE_SEQUENCE_MIN_CHUNKS:
        cu_single, cu_several = cu_seqlens_by_count
        launches = [(cu_single, False), (cu_several, True)]
    for cu, padded in launches:
        kernel.launch(
            k=k,
            w=w,
            u=u,
            v_new=u,
            g=g,
            h=h,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu,
            chunk_offsets=chunk_offsets,
            track_state=None,
            track_chunk_idx=None,
            inplace_update=inplace_update,
            chunk_size=CHUNK_SIZE,
            padded_tables=padded,
        )
    return h


def _state_then_output(
    q,
    k,
    w,
    u,
    g,
    *,
    initial_state,
    initial_state_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    inplace_update,
    save_h,
    o,
    captured,
    cu_seqlens_by_count,
):
    """gdn_gfx1250_gluon.chunk_gdn_h_o in two launches. The recurrence is a serial chain,
    the output is not: apart, the chain has less to do a step, and the output runs on
    every CU with q k^T shared by the three heads of a key head."""
    if captured:
        v_new = u
        h = _captured_recurrence(
            k,
            w,
            u,
            g,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            cu_seqlens_by_count=cu_seqlens_by_count,
            num_chunks=len(chunk_indices),
            chunk_offsets=chunk_offsets,
            inplace_update=inplace_update,
        )
    else:
        h, v_new = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            inplace_update=inplace_update,
            inplace_v_new=True,
        )
    if o is None:
        o = torch.empty_like(v_new)
    gfx1250_kernels("chunk_o_gfx1250").launch(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=k.shape[-1] ** -0.5,
        chunk_size=CHUNK_SIZE,
    )
    return o, h if save_h else None


def chunk_gated_delta_rule_gfx1250(
    q,
    k,
    v,
    A_log,
    a,
    b,
    dt_bias,
    *,
    initial_state,
    initial_state_indices,
    cu_seqlens,
    inplace_update,
    save_h,
    o=None,
    chunk_tables=None,
    captured=False,
    cu_seqlens_by_count=None,
):
    """(o, h or None) of chunk_gated_delta_rule(q, k, v, *fused_gdn_gating(A_log, a, b,
    dt_bias), use_qk_l2norm_in_kernel=True) for the inputs Gfx1250GDNKernel checks.
    ``chunk_tables``: build_prefill_metadata's; without them the lengths are read back.
    ``captured``: for a graph replayed with other batches. The tables may hold empty
    sequences and T unused rows, which come out zero; the host's launches cost nothing
    then, so the steps are split at every length. ``cu_seqlens_by_count``: see
    _captured_recurrence."""
    if chunk_tables is None:
        chunk_tables = (
            prepare_chunk_indices(cu_seqlens, CHUNK_SIZE),
            prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE),
        )
    chunk_indices, chunk_offsets = chunk_tables
    g, beta = gdn_gate_cumsum(A_log, a, b, dt_bias, cu_seqlens, chunk_indices)
    output_kernel = gfx1250_kernels("chunk_o_gfx1250")
    split = output_kernel is not None and (
        captured or len(chunk_indices) >= _SPLIT_MIN_CHUNKS
    )
    split_output = split and v.shape[2] == output_kernel.HEADS_PER_KEY * k.shape[2]
    if split_output:
        q, k = l2norm_fwd(q), l2norm_fwd(k)
    else:
        q, k, A_qk = qk_l2norm_gated_qk(q, k, g, cu_seqlens, chunk_indices)
    if not split:
        w, u = chunk_gdn_kkt_w_u(k, v, g, beta, cu_seqlens, chunk_indices)
    else:
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=CHUNK_SIZE,
            chunk_indices=chunk_indices,
        )
    if captured:
        if o is None:
            o = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        zero_tail_rows(o, cu_seqlens[-1:])
    if split_output:
        return _state_then_output(
            q,
            k,
            w,
            u,
            g,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            inplace_update=inplace_update,
            save_h=save_h,
            o=o,
            captured=captured,
            cu_seqlens_by_count=cu_seqlens_by_count,
        )
    return gdn_gfx1250_gluon.chunk_gdn_h_o(
        q,
        k,
        w,
        u,
        g,
        A_qk,
        k.shape[-1] ** -0.5,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        chunk_indices,
        inplace_update,
        chunk_offsets if save_h else None,
        o,
    )


# fused_gdn_gating's arguments, which the backend passes when it defers the gates
_GATE_ARGS = ("A_log", "a", "b", "dt_bias")


def _head_rows(x: torch.Tensor, heads: int) -> bool:
    # [1, T, heads, 128] with any token stride, head stride 128 and unit inner stride
    return x.shape[2:] == (heads, 128) and x.stride(-1) == 1 and x.stride(-2) == 128


class Gfx1250GDNKernel(TritonGDNKernel):
    """TritonGDNKernel whose extend runs the fused chain when _fused_supported holds.
    The chain computes the gates, so the backend passes a / b instead of g / beta; every
    other call takes the Triton extend with fused_gdn_gating's g / beta."""

    defers_prefill_gates = True
    prefers_prefill_graph = True

    def build_prefill_metadata(
        self, seq_lens_cpu: Sequence[int], *, cu_seqlens: torch.Tensor
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(chunk_indices, chunk_offsets) of the batch; None if the host's lengths leave
        out padding sequences of cu_seqlens, whose lengths then come from the device."""
        if len(seq_lens_cpu) != cu_seqlens.shape[0] - 1:
            return None
        return chunk_tables_from_lens(
            seq_lens_cpu, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens
        )

    @staticmethod
    def _captured_supported(k, v):
        """Only the split steps skip the empty sequences and chunks of captured tables."""
        output_kernel = gfx1250_kernels("chunk_o_gfx1250")
        return (
            output_kernel is not None
            and v.shape[2] == output_kernel.HEADS_PER_KEY * k.shape[2]
        )

    @staticmethod
    def _fused_supported(q, k, v, ssm_states, cache_indices, cu_seqlens, kwargs):
        A_log, a, b, dt_bias = (kwargs.get(n) for n in _GATE_ARGS)
        if any(x is None for x in (A_log, a, b, dt_bias, cu_seqlens)):
            return False
        if q.dim() != 4 or v.dim() != 4:
            return False
        T, Hg, H = q.shape[1], q.shape[2], v.shape[2]
        return (
            q.shape[0] == 1
            # Shorter batches keep the Triton chain, whose output kernel shrinks its
            # chunk for them.
            and T >= CHUNK_SIZE
            and k.shape == q.shape
            and v.shape[:2] == q.shape[:2]
            and H % Hg == 0
            and _head_rows(q, Hg)
            and _head_rows(k, Hg)
            and _head_rows(v, H)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and a.shape == b.shape == (T, H)
            and a.stride(1) == b.stride(1) == 1
            and A_log.shape == dt_bias.shape == (H,)
            and A_log.is_contiguous()
            and dt_bias.is_contiguous()
            and ssm_states.shape[1:] == (H, 128, 128)
            and has_packed_slots(ssm_states)
            and cache_indices.shape == (len(cu_seqlens) - 1,)
            # mapped outputs and the fp32 track snapshot
            and all(
                kwargs.get(n) is None for n in ("out", "output_indices", "track_state")
            )
            and not is_batch_invariant_mode_enabled()
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        **kwargs,
    ) -> tuple:
        gates = tuple(kwargs.get(n) for n in _GATE_ARGS)
        chunk_tables = kwargs.get("prefill_metadata")
        captured = kwargs.get("chunk_indices") is not None
        if captured:
            chunk_tables = kwargs["chunk_indices"], kwargs["chunk_offsets"]
        if (
            g is None
            and use_qk_l2norm_in_kernel
            and self._fused_supported(
                q, k, v, ssm_states, cache_indices, query_start_loc, kwargs
            )
            and (not captured or self._captured_supported(k, v))
        ):
            o = kwargs.get("output")
            if not (
                o is not None
                and o.dtype == v.dtype
                and o.shape == v.shape
                and o.is_contiguous()
            ):
                o = None
            o, h = chunk_gated_delta_rule_gfx1250(
                q,
                k,
                v,
                *gates,
                initial_state=ssm_states,
                initial_state_indices=cache_indices,
                cu_seqlens=query_start_loc,
                inplace_update=inplace_update,
                save_h=bool(kwargs.get("needs_track_state", False)),
                o=o,
                chunk_tables=chunk_tables,
                captured=captured,
                cu_seqlens_by_count=kwargs.get("cu_seqlens_by_count"),
            )
            return o, None, h
        if g is None:
            g, beta = fused_gdn_gating(*gates)
        if chunk_tables is not None:
            # Also right for the smaller output chunks of a batch below CHUNK_SIZE tokens:
            # they hold the whole batch, so every sequence is one chunk of either size.
            kwargs["chunk_indices"], kwargs["chunk_offsets"] = chunk_tables
        return super().extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            inplace_update=inplace_update,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )
