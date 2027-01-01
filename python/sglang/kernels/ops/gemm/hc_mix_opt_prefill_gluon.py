"""Gluon (gfx1250) kernels of ``hc_mix_opt_prefill``. In the down and up projections the
Tensor Data Mover streams every operand into LDS while the chunk before is computed, and
writes the results: a wave's own stores of a WMMA tile cover parts of cache lines."""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

_NI_PAD = 16  # Narrowest WMMA tile; holds the inject columns of every branch.


@gluon.constexpr_function
def _smem(*shape: int, pad: int = 8):
    """Rows of the tile ``pad`` elements out of step, so that a wave's lanes hit
    different LDS banks."""
    order = list(range(len(shape)))[::-1]
    return ttgl.PaddedSharedLayout.with_identity_for([[shape[-1], pad]], shape, order)


@gluon.constexpr_function
def _smem_f32(rows: int, cols: int):
    """``_smem`` for FP32; the Data Mover cannot skip padding behind more than 256 of them."""
    if cols > 256:
        return ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    return _smem(rows, cols, pad=4)


@gluon.constexpr_function
def _tile_layout(cols: int, cols_per_lane: int, warps: int):
    """Rows over the warps, neighbouring columns in a lane."""
    lanes = cols // cols_per_lane
    return ttgl.BlockedLayout(
        [1, cols_per_lane], [32 // lanes, lanes], [warps, 1], [1, 0]
    )


@gluon.constexpr_function
def _acc_layout(rows: int, cols: int, warps: int):
    """The 16 x 16 WMMA tiles of [rows, cols] over the warps: up to four along the columns,
    the others along the rows; warps left over repeat them."""
    warps_n = min(4, cols // 16)
    warps_m = min(warps // warps_n, rows // 16)
    log2 = lambda n: n.bit_length() - 1
    bases = [[0, 1 << b] for b in range(log2(warps_n))]
    bases += [[1 << b, 0] for b in range(log2(warps_m))]
    bases += [[0, 0]] * (log2(warps) - len(bases))
    return ttgl.amd.AMDWMMALayout(3, True, bases, [], [16, 16, 32])


@gluon.jit
def _sigmoid(x):
    # 1 / d as rsqrt(d * d): the division expands to a scaled sequence per element.
    d = 1.0 + ttgl.exp2(x * -1.4426950408889634)
    return ttgl.rsqrt(d * d)


@gluon.jit
def _down_chunk(
    x,
    y,
    a_buf,
    w1_buf,
    w2_buf,
    w_i_buf,
    norm_w_buf,
    gate,
    mask_m,
    offs_m,
    x_ptr,
    stride_x,
    acc1,
    acc2,
    acc_i,
    ss,
    N2: ttgl.constexpr,
    NI: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    FIRST: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    BLK: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ACC_I: ttgl.constexpr,
):
    """Combine, square sum, norm weight and WMMAs of one K chunk: the streams x, y in
    registers, the weights in LDS; ``a_buf`` takes the normalized operand."""
    dt: ttgl.constexpr = x_ptr.dtype.element_ty
    offs_k = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(0, BLK))
    norm_w = norm_w_buf.load(layout=BLK).to(ttgl.float32)
    if PENDING:
        x = (x.to(ttgl.float32) + gate[:, None] * y.to(ttgl.float32)).to(dt)
        if FIRST:
            cdna5.buffer_store(
                x,
                x_ptr,
                (offs_m * stride_x)[:, None] + offs_k[None, :],
                mask=mask_m[:, None],
            )
    xf = x.to(ttgl.float32)
    ss += ttgl.sum(xf * xf, axis=1)
    a_buf.store((xf * (1.0 + norm_w)).to(dt))
    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    if NI > 0:
        OPA_I: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC_I, 8)
        OPB_I: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC_I, 8)
    a = a_buf.load(layout=OPA)
    if NI > 0:
        a_i = a_buf.load(layout=OPA_I)
    b1 = w1_buf.permute([1, 0]).load(layout=OPB)
    if N2 > 0:
        b2 = w2_buf.permute([1, 0]).load(layout=OPB)
    if NI > 0:
        b_i = w_i_buf.permute([1, 0]).load(layout=OPB_I)
    if BLOCK_M > 32:
        # An empty instruction the compiler may not move the loads past: next to their
        # products, a wave would wait for LDS every four products. The loads' order matters
        # for a 128-row block: it just fits the registers.
        ttgl.inline_asm("", "~{memory}")
    acc1 = cdna5.wmma(a, b1, acc1)
    if N2 > 0:
        acc2 = cdna5.wmma(a, b2, acc2)
    if NI > 0:
        acc_i = cdna5.wmma(a_i, b_i, acc_i)
    return acc1, acc2, acc_i, ss


@gluon.jit
def _load_streams(h, y, off_h, off_y, mask, PENDING: ttgl.constexpr):
    """One chunk of the residual streams and, with PENDING, of the block output."""
    x = cdna5.buffer_load(h, off_h, mask=mask, other=0.0)
    if PENDING:
        return x, cdna5.buffer_load(y, off_y, mask=mask, other=0.0)
    return x, x


@gluon.jit
def _down_columns(
    h_ptr,
    y_ptr,
    g_ptr,
    x_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    num_rows,
    stride_h,
    stride_y,
    stride_x,
    inv_hc,
    K: ttgl.constexpr,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    NI_PAD: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    DIRECT: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    NUM_BUFFERS: ttgl.constexpr,
    NUM_WARPS: ttgl.constexpr,
    N0: ttgl.constexpr,
    N1: ttgl.constexpr,
    N2: ttgl.constexpr,
    NI: ttgl.constexpr,
    FIRST: ttgl.constexpr,
):
    """Columns [N0, N0 + N1 + N2) of the down projection and, with NI, the inject columns;
    the FIRST part of the columns also writes the streams and their square sums.

    DIRECT: the streams go from memory into registers, a chunk ahead, and leave the LDS to
    the weights and one operand tile, so that a second program fits the WGP."""
    ttgl.static_assert(not DIRECT or NUM_BUFFERS == 2, "one chunk ahead")
    KS: ttgl.constexpr = HS // SPB
    NUM_K: ttgl.constexpr = KS // BLOCK_K
    BLK: ttgl.constexpr = _tile_layout(BLOCK_K, 8, NUM_WARPS)
    ACC: ttgl.constexpr = _acc_layout(BLOCK_M, N1, NUM_WARPS)
    ACC_I: ttgl.constexpr = _acc_layout(BLOCK_M, NI_PAD, NUM_WARPS)
    X_SMEM: ttgl.constexpr = _smem(BLOCK_M, BLOCK_K)
    NORM_SMEM: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    W1_SMEM: ttgl.constexpr = _smem(N1, BLOCK_K)
    P1_SMEM: ttgl.constexpr = _smem_f32(BLOCK_M, N1)
    LAST: ttgl.constexpr = NUM_BUFFERS - 1
    STREAMS: ttgl.constexpr = 0 if DIRECT else (2 if PENDING else 1)
    COPIES: ttgl.constexpr = 2 + STREAMS + (1 if N2 > 0 else 0) + (1 if NI > 0 else 0)
    dt: ttgl.constexpr = h_ptr.dtype.element_ty
    m0 = ttgl.program_id(0) * BLOCK_M
    s = ttgl.program_id(1)
    c = s // SPB
    k0 = s * KS
    m64 = m0.to(ttgl.int64)
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, BLK)
    offs_m = ttgl.arange(0, BLOCK_M, layout=ROWS)
    mask_m = m0 + offs_m < num_rows

    NUM_X: ttgl.constexpr = 1 if DIRECT else NUM_BUFFERS
    x_buf = ttgl.allocate_shared_memory(dt, [NUM_X, BLOCK_M, BLOCK_K], X_SMEM)
    w1_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, N1, BLOCK_K], W1_SMEM)
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=h_ptr + m64 * stride_h + k0,
        shape=(num_rows - m0, KS),
        strides=(stride_h, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=X_SMEM,
    )
    w1_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_down_ptr + N0 * K + k0,
        shape=(N1, KS),
        strides=(K, 1),
        block_shape=(N1, BLOCK_K),
        layout=W1_SMEM,
    )
    if N2 > 0:
        W2_SMEM: ttgl.constexpr = _smem(N2, BLOCK_K)
        w2_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, N2, BLOCK_K], W2_SMEM)
        w2_desc = cdna5.tdm.make_tensor_descriptor(
            base=w_down_ptr + (N0 + N1) * K + k0,
            shape=(N2, KS),
            strides=(K, 1),
            block_shape=(N2, BLOCK_K),
            layout=W2_SMEM,
        )
    else:
        w2_buf = w1_buf
    if NI > 0:
        WI_SMEM: ttgl.constexpr = _smem(NI_PAD, BLOCK_K)
        w_i_buf = ttgl.allocate_shared_memory(
            dt, [NUM_BUFFERS, NI_PAD, BLOCK_K], WI_SMEM
        )
        w_i_desc = cdna5.tdm.make_tensor_descriptor(
            base=w_inject_ptr + k0,
            shape=(NI, KS),
            strides=(K, 1),
            block_shape=(NI_PAD, BLOCK_K),
            layout=WI_SMEM,
        )
    else:
        w_i_buf = w1_buf
    norm_w_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, 1, BLOCK_K], NORM_SMEM)
    norm_w_desc = cdna5.tdm.make_tensor_descriptor(
        base=norm_w_ptr + k0,
        shape=(1, KS),
        strides=(K, 1),
        block_shape=(1, BLOCK_K),
        layout=NORM_SMEM,
    )
    if STREAMS == 2:
        y_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, BLOCK_M, BLOCK_K], X_SMEM)
        y_desc = cdna5.tdm.make_tensor_descriptor(
            base=y_ptr + m64 * stride_y + (k0 - c * HS),
            shape=(num_rows - m0, KS),
            strides=(stride_y, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=X_SMEM,
        )
    else:
        y_buf = x_buf
    if PENDING:
        g = ttgl.load(g_ptr + (m0 + offs_m) * HC + c, mask=mask_m, other=0.0)
        gate = 2.0 * _sigmoid(g * inv_hc)
    else:
        gate = ttgl.zeros([BLOCK_M], ttgl.float32, ROWS)

    acc1 = ttgl.zeros([BLOCK_M, N1], ttgl.float32, ACC)
    acc2 = ttgl.zeros([BLOCK_M, max(N2, 16)], ttgl.float32, ACC)
    acc_i = ttgl.zeros([BLOCK_M, NI_PAD], ttgl.float32, ACC_I)
    ss = ttgl.zeros([BLOCK_M], ttgl.float32, ROWS)
    x_out = x_ptr + m64 * stride_x + k0
    if DIRECT:
        offs_k = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(0, BLK))
        mask = mask_m[:, None] & (offs_k < KS)[None, :]
        off_h = (offs_m * stride_h)[:, None] + offs_k[None, :]
        off_y = (offs_m * stride_y)[:, None] + offs_k[None, :]
        h = h_ptr + m64 * stride_h + k0
        y_in = y_ptr + m64 * stride_y + (k0 - c * HS)
        x, y = _load_streams(h, y_in, off_h, off_y, mask, PENDING)
    for i in ttgl.static_range(LAST):
        if STREAMS > 0:
            cdna5.tdm.async_load(x_desc, [0, i * BLOCK_K], x_buf.index(i))
        if STREAMS == 2:
            cdna5.tdm.async_load(y_desc, [0, i * BLOCK_K], y_buf.index(i))
        cdna5.tdm.async_load(w1_desc, [0, i * BLOCK_K], w1_buf.index(i))
        if N2 > 0:
            cdna5.tdm.async_load(w2_desc, [0, i * BLOCK_K], w2_buf.index(i))
        if NI > 0:
            cdna5.tdm.async_load(w_i_desc, [0, i * BLOCK_K], w_i_buf.index(i))
        cdna5.tdm.async_load(norm_w_desc, [0, i * BLOCK_K], norm_w_buf.index(i))
    for i in range(NUM_K - LAST):
        nxt = i + LAST
        b = nxt % NUM_BUFFERS
        if STREAMS > 0:
            cdna5.tdm.async_load(x_desc, [0, nxt * BLOCK_K], x_buf.index(b))
        if STREAMS == 2:
            cdna5.tdm.async_load(y_desc, [0, nxt * BLOCK_K], y_buf.index(b))
        cdna5.tdm.async_load(w1_desc, [0, nxt * BLOCK_K], w1_buf.index(b))
        if N2 > 0:
            cdna5.tdm.async_load(w2_desc, [0, nxt * BLOCK_K], w2_buf.index(b))
        if NI > 0:
            cdna5.tdm.async_load(w_i_desc, [0, nxt * BLOCK_K], w_i_buf.index(b))
        cdna5.tdm.async_load(norm_w_desc, [0, nxt * BLOCK_K], norm_w_buf.index(b))
        if DIRECT:
            h_i, y_i = h + (i + 1) * BLOCK_K, y_in + (i + 1) * BLOCK_K
            x_next, y_next = _load_streams(h_i, y_i, off_h, off_y, mask, PENDING)
        cdna5.tdm.async_wait(LAST * COPIES)
        b = i % NUM_BUFFERS
        if not DIRECT:
            x = x_buf.index(b).load(layout=BLK)
            y = y_buf.index(b).load(layout=BLK)
        acc1, acc2, acc_i, ss = _down_chunk(
            x,
            y,
            x_buf.index(b % NUM_X),
            w1_buf.index(b),
            w2_buf.index(b),
            w_i_buf.index(b),
            norm_w_buf.index(b),
            gate,
            mask_m,
            offs_m,
            x_out + i * BLOCK_K,
            stride_x,
            acc1,
            acc2,
            acc_i,
            ss,
            N2,
            NI,
            PENDING,
            FIRST,
            BLOCK_M,
            BLOCK_K,
            BLK,
            ACC,
            ACC_I,
        )
        if DIRECT:
            x, y = x_next, y_next
    for j in ttgl.static_range(LAST):
        cdna5.tdm.async_wait((LAST - 1 - j) * COPIES)
        b = (NUM_K - LAST + j) % NUM_BUFFERS
        if not DIRECT:
            x = x_buf.index(b).load(layout=BLK)
            y = y_buf.index(b).load(layout=BLK)
        acc1, acc2, acc_i, ss = _down_chunk(
            x,
            y,
            x_buf.index(b % NUM_X),
            w1_buf.index(b),
            w2_buf.index(b),
            w_i_buf.index(b),
            norm_w_buf.index(b),
            gate,
            mask_m,
            offs_m,
            x_out + (NUM_K - LAST + j) * BLOCK_K,
            stride_x,
            acc1,
            acc2,
            acc_i,
            ss,
            N2,
            NI,
            PENDING,
            FIRST,
            BLOCK_M,
            BLOCK_K,
            BLK,
            ACC,
            ACC_I,
        )

    S: ttgl.constexpr = HC * SPB
    if FIRST:
        ttgl.store(ss_ptr + (m0 + offs_m) * S + s, ss, mask=mask_m)
    # All tiles are in LDS before the first copy starts: they share no buffer.
    p1_buf = ttgl.allocate_shared_memory(ttgl.float32, [BLOCK_M, N1], P1_SMEM)
    p1_buf.store(acc1)
    if N2 > 0:
        P2_SMEM: ttgl.constexpr = _smem_f32(BLOCK_M, N2)
        p2_buf = ttgl.allocate_shared_memory(ttgl.float32, [BLOCK_M, N2], P2_SMEM)
        p2_buf.store(acc2)
    if NI > 0:
        PI_SMEM: ttgl.constexpr = _smem_f32(BLOCK_M, NI_PAD)
        p_i_buf = ttgl.allocate_shared_memory(ttgl.float32, [BLOCK_M, NI_PAD], PI_SMEM)
        p_i_buf.store(acc_i)
    part = part_ptr + (m64 * S + s) * NP
    p1_desc = cdna5.tdm.make_tensor_descriptor(
        base=part,
        shape=(num_rows - m0, NP),
        strides=(S * NP, 1),
        block_shape=(BLOCK_M, N1),
        layout=P1_SMEM,
    )
    cdna5.tdm.async_store(p1_desc, [0, N0], p1_buf)
    if N2 > 0:
        p2_desc = cdna5.tdm.make_tensor_descriptor(
            base=part,
            shape=(num_rows - m0, NP),
            strides=(S * NP, 1),
            block_shape=(BLOCK_M, N2),
            layout=P2_SMEM,
        )
        cdna5.tdm.async_store(p2_desc, [0, N0 + N1], p2_buf)
    if NI > 0:
        p_i_desc = cdna5.tdm.make_tensor_descriptor(
            base=part,
            shape=(num_rows - m0, NP),
            strides=(S * NP, 1),
            block_shape=(BLOCK_M, NI_PAD),
            layout=PI_SMEM,
        )
        cdna5.tdm.async_store(p_i_desc, [0, R], p_i_buf)
    cdna5.tdm.async_wait(0)


@gluon.jit
def _hc_prefill_down_kernel(
    h_ptr,
    y_ptr,
    g_ptr,
    x_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    num_rows,
    stride_h,
    stride_y,
    stride_x,
    inv_hc,
    K: ttgl.constexpr,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    NI_PAD: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    DIRECT: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    NUM_BUFFERS: ttgl.constexpr,
    NUM_WARPS: ttgl.constexpr,
    PARTS: ttgl.constexpr,
):
    """part[m, s, :] = (x * (1 + w))[m, split s] @ [w_down, w_inject].T of that split and
    ss[m, s] = sum(x[m, split s]^2), split s = s % SPB of branch s // SPB.
    PARTS: (first column, widths N1 and N2, inject columns) of each part of the columns."""
    for p in ttgl.static_range(len(PARTS)):
        if ttgl.program_id(2) == p:
            _down_columns(
                h_ptr,
                y_ptr,
                g_ptr,
                x_ptr,
                w_down_ptr,
                w_inject_ptr,
                norm_w_ptr,
                part_ptr,
                ss_ptr,
                num_rows,
                stride_h,
                stride_y,
                stride_x,
                inv_hc,
                K,
                HS,
                HC,
                R,
                NI_PAD,
                NP,
                SPB,
                PENDING,
                DIRECT,
                BLOCK_M,
                BLOCK_K,
                NUM_BUFFERS,
                NUM_WARPS,
                PARTS[p][0],
                PARTS[p][1],
                PARTS[p][2],
                PARTS[p][3],
                p == 0,
            )


@gluon.jit
def _load_split(part, ss, off, off_s, mask, mask_m):
    return (
        cdna5.buffer_load(part, off, mask=mask, other=0.0),
        cdna5.buffer_load(ss, off_s, mask=mask_m, other=0.0),
    )


@gluon.jit
def _load_branch(
    part,
    ss,
    off,
    off_s,
    mask,
    mask_m,
    SPB: ttgl.constexpr,
    NP: ttgl.constexpr,
):
    """(partial products, square sums) of a branch's splits; absent ones repeat."""
    s0 = _load_split(part, ss, off, off_s, mask, mask_m)
    s1 = s0
    s2 = s0
    s3 = s0
    if SPB > 1:
        s1 = _load_split(part + NP, ss + 1, off, off_s, mask, mask_m)
    if SPB > 2:
        s2 = _load_split(part + 2 * NP, ss + 2, off, off_s, mask, mask_m)
        s3 = _load_split(part + 3 * NP, ss + 3, off, off_s, mask, mask_m)
    return s0, s1, s2, s3


@gluon.jit
def _reduce_branch(splits, eps, HS: ttgl.constexpr, SPB: ttgl.constexpr):
    """(products summed over the splits, rstd of the branch)."""
    s0, s1, s2, s3 = splits
    p = s0[0]
    ss = s0[1]
    if SPB == 2:
        p = s0[0] + s1[0]
        ss = s0[1] + s1[1]
    if SPB == 4:
        p = (s0[0] + s1[0]) + (s2[0] + s3[0])
        ss = (s0[1] + s2[1]) + (s1[1] + s3[1])
    return p, ttgl.rsqrt(ss / HS + eps)


@gluon.jit
def _hc_prefill_reduce_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    g_ptr,
    rstd_ptr,
    num_rows,
    stride_rstd,
    inv_hc,
    eps,
    HC: ttgl.constexpr,
    HS: ttgl.constexpr,
    R: ttgl.constexpr,
    NI: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_R: ttgl.constexpr,
    NUM_WARPS: ttgl.constexpr,
):
    """grid (row block, R / BLOCK_R + 1): t chunks; the last column of programs writes the
    per-branch rstd and the inject logits. A lane holds all splits of its elements, so
    nothing passes between lanes."""
    ttgl.static_assert(HC == 2 or HC == 4, "one sum per branch, written out")
    ttgl.static_assert(SPB == 1 or SPB == 2 or SPB == 4)
    BLK: ttgl.constexpr = _tile_layout(BLOCK_R, 4, NUM_WARPS)
    S: ttgl.constexpr = HC * SPB
    m0 = ttgl.program_id(0) * BLOCK_M
    m64 = m0.to(ttgl.int64)
    r0 = ttgl.program_id(1) * BLOCK_R
    offs_m = ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, BLK))
    offs_r = ttgl.arange(0, BLOCK_R, layout=ttgl.SliceLayout(0, BLK))
    mask_m = m0 + offs_m < num_rows
    mask = mask_m[:, None] & (r0 + offs_r < NP)[None, :]
    part = part_ptr + m64 * (S * NP) + r0
    ss = ss_ptr + m64 * S
    off = (offs_m * (S * NP))[:, None] + offs_r[None, :]
    off_s = offs_m * S
    BP: ttgl.constexpr = SPB * NP
    b0 = _load_branch(part, ss, off, off_s, mask, mask_m, SPB, NP)
    b1 = _load_branch(part + BP, ss + SPB, off, off_s, mask, mask_m, SPB, NP)
    if HC == 4:
        b2 = _load_branch(
            part + 2 * BP, ss + 2 * SPB, off, off_s, mask, mask_m, SPB, NP
        )
        b3 = _load_branch(
            part + 3 * BP, ss + 3 * SPB, off, off_s, mask, mask_m, SPB, NP
        )
    p0, rstd0 = _reduce_branch(b0, eps, HS, SPB)
    p1, rstd1 = _reduce_branch(b1, eps, HS, SPB)
    # The selects keep a product out of a fused multiply-add: every product is rounded.
    a0 = ttgl.where(mask, p0 * rstd0[:, None], 0.0)
    a1 = p1 * rstd1[:, None]
    if HC == 4:
        p2, rstd2 = _reduce_branch(b2, eps, HS, SPB)
        p3, rstd3 = _reduce_branch(b3, eps, HS, SPB)
        a2 = ttgl.where(mask, p2 * rstd2[:, None], 0.0)
        a3 = p3 * rstd3[:, None]
        if SPB == 1:
            a = (a0 + a1) + (a2 + a3)
        else:
            a1 = ttgl.where(mask, a1, 0.0)
            a3 = ttgl.where(mask, a3, 0.0)
            a = (a0 + a2) + (a1 + a3)
    else:
        a = a0 + a1
    if r0 < R:
        a = a * inv_hc
        cdna5.buffer_store(
            (a * _sigmoid(a)).to(t_ptr.dtype.element_ty),
            t_ptr + m64 * R + r0,
            (offs_m * R)[:, None] + offs_r[None, :],
            mask=mask_m[:, None],
        )
    else:
        rstd = rstd_ptr + m0
        cdna5.buffer_store(rstd0, rstd, offs_m, mask=mask_m)
        cdna5.buffer_store(rstd1, rstd + stride_rstd, offs_m, mask=mask_m)
        if HC == 4:
            cdna5.buffer_store(rstd2, rstd + 2 * stride_rstd, offs_m, mask=mask_m)
            cdna5.buffer_store(rstd3, rstd + 3 * stride_rstd, offs_m, mask=mask_m)
        if NI > 0:
            cdna5.buffer_store(
                a,
                g_ptr + m64 * NI,
                (offs_m * NI)[:, None] + offs_r[None, :],
                mask=mask_m[:, None] & (offs_r < NI)[None, :],
            )


@gluon.jit
def _gated_branch(acc, x_buf, norm_w_buf, rstd_buf):
    """sigmoid(acc) * normed residual of one branch, in the accumulator's layout."""
    ACC: ttgl.constexpr = acc.type.layout
    rstd = rstd_buf.load(layout=ttgl.SliceLayout(1, ACC))
    norm_w = 1.0 + norm_w_buf.load(layout=ttgl.SliceLayout(0, ACC)).to(ttgl.float32)
    x = x_buf.load(layout=ACC).to(ttgl.float32)
    return _sigmoid(acc) * (x * norm_w[None, :]) * rstd[:, None]


@gluon.jit
def _hc_prefill_up_kernel(
    t_ptr,
    w_up_ptr,
    x_ptr,
    norm_w_ptr,
    rstd_ptr,
    out_ptr,
    num_rows,
    stride_rstd,
    stride_x,
    stride_out,
    inv_hc,
    HC: ttgl.constexpr,
    HS: ttgl.constexpr,
    R: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_J: ttgl.constexpr,
    BLOCK_R: ttgl.constexpr,
    NUM_BUFFERS: ttgl.constexpr,
    X_LAST: ttgl.constexpr,
    NUM_WARPS: ttgl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]

    X_LAST: the residual tile takes the LDS of the weights when they are used up, and a
    wave holds half a chunk of operands at a time. Two programs then share a WGP, and one
    computes while the other waits for its first or last copies."""
    ttgl.static_assert(HC == 2 or HC == 4, "one accumulator per branch, written out")
    NUM_R: ttgl.constexpr = R // BLOCK_R
    STEP_R: ttgl.constexpr = BLOCK_R // 2 if X_LAST else BLOCK_R
    EARLY: ttgl.constexpr = 2 if X_LAST else 3
    ACC: ttgl.constexpr = _acc_layout(BLOCK_M, BLOCK_J, NUM_WARPS)
    T_SMEM: ttgl.constexpr = _smem(BLOCK_M, BLOCK_R)
    W_SMEM: ttgl.constexpr = _smem(HC, BLOCK_J, BLOCK_R)
    X_SMEM: ttgl.constexpr = _smem(HC, BLOCK_M, BLOCK_J)
    NORM_SMEM: ttgl.constexpr = _smem(HC, BLOCK_J)
    RSTD_SMEM: ttgl.constexpr = _smem_f32(HC, BLOCK_M)
    OUT_SMEM: ttgl.constexpr = _smem(BLOCK_M, BLOCK_J)
    dt: ttgl.constexpr = x_ptr.dtype.element_ty
    m0 = ttgl.program_id(0) * BLOCK_M
    j0 = ttgl.program_id(1) * BLOCK_J
    m64 = m0.to(ttgl.int64)
    t_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, BLOCK_M, BLOCK_R], T_SMEM)
    w_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, HC, BLOCK_J, BLOCK_R], W_SMEM)
    t_desc = cdna5.tdm.make_tensor_descriptor(
        base=t_ptr + m64 * R,
        shape=(num_rows - m0, R),
        strides=(R, 1),
        block_shape=(BLOCK_M, BLOCK_R),
        layout=T_SMEM,
    )
    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_up_ptr + j0 * R,
        shape=(HC, BLOCK_J, R),
        strides=(HS * R, R, 1),
        block_shape=(HC, BLOCK_J, BLOCK_R),
        layout=W_SMEM,
    )
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=x_ptr + m64 * stride_x + j0,
        shape=(HC, num_rows - m0, BLOCK_J),
        strides=(HS, stride_x, 1),
        block_shape=(HC, BLOCK_M, BLOCK_J),
        layout=X_SMEM,
    )
    norm_w_buf = ttgl.allocate_shared_memory(dt, [HC, BLOCK_J], NORM_SMEM)
    norm_w_desc = cdna5.tdm.make_tensor_descriptor(
        base=norm_w_ptr + j0,
        shape=(HC, BLOCK_J),
        strides=(HS, 1),
        block_shape=(HC, BLOCK_J),
        layout=NORM_SMEM,
    )
    rstd_buf = ttgl.allocate_shared_memory(ttgl.float32, [HC, BLOCK_M], RSTD_SMEM)
    rstd_desc = cdna5.tdm.make_tensor_descriptor(
        base=rstd_ptr + m0,
        shape=(HC, num_rows - m0),
        strides=(stride_rstd, 1),
        block_shape=(HC, BLOCK_M),
        layout=RSTD_SMEM,
    )
    # The first NUM_BUFFERS chunks, then what the epilogue reads, then the rest as buffers
    # come free.
    for i in ttgl.static_range(min(NUM_BUFFERS, NUM_R)):
        cdna5.tdm.async_load(t_desc, [0, i * BLOCK_R], t_buf.index(i))
        cdna5.tdm.async_load(w_desc, [0, 0, i * BLOCK_R], w_buf.index(i))
    if not X_LAST:
        x_buf = ttgl.allocate_shared_memory(dt, [HC, BLOCK_M, BLOCK_J], X_SMEM)
        cdna5.tdm.async_load(x_desc, [0, 0, 0], x_buf)
    cdna5.tdm.async_load(rstd_desc, [0, 0], rstd_buf)
    cdna5.tdm.async_load(norm_w_desc, [0, 0], norm_w_buf)

    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    acc0 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc1 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc2 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc3 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    for i in ttgl.static_range(NUM_R):
        # Copies complete in order: two for every later chunk, and the epilogue's.
        if i < NUM_BUFFERS:
            cdna5.tdm.async_wait((min(i + NUM_BUFFERS, NUM_R) - 1 - i) * 2 + EARLY)
        else:
            cdna5.tdm.async_wait((min(i + NUM_BUFFERS, NUM_R) - 1 - i) * 2)
        t_chunk = t_buf.index(i % NUM_BUFFERS)
        w_chunk = w_buf.index(i % NUM_BUFFERS).reshape([HC * BLOCK_J, BLOCK_R])
        for r in ttgl.static_range(0, BLOCK_R, STEP_R):
            a = t_chunk.slice(r, STEP_R, dim=1).load(layout=OPA)
            w = w_chunk.slice(r, STEP_R, dim=1)
            b0 = w.slice(0 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
            b1 = w.slice(1 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
            if HC == 4:
                b2 = w.slice(2 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
                b3 = w.slice(3 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
            if r + STEP_R == BLOCK_R and i + NUM_BUFFERS < NUM_R:
                r0 = (i + NUM_BUFFERS) * BLOCK_R
                cdna5.tdm.async_load(t_desc, [0, r0], t_buf.index(i % NUM_BUFFERS))
                cdna5.tdm.async_load(w_desc, [0, 0, r0], w_buf.index(i % NUM_BUFFERS))
            acc0 = cdna5.wmma(a, b0, acc0)
            acc1 = cdna5.wmma(a, b1, acc1)
            if HC == 4:
                acc2 = cdna5.wmma(a, b2, acc2)
                acc3 = cdna5.wmma(a, b3, acc3)
    if X_LAST:
        x_buf = ttgl.allocate_shared_memory(dt, [HC, BLOCK_M, BLOCK_J], X_SMEM)
        cdna5.tdm.async_load(x_desc, [0, 0, 0], x_buf)
    cdna5.tdm.async_wait(0)

    x = x_buf.reshape([HC * BLOCK_M, BLOCK_J])
    nw = norm_w_buf.reshape([HC * BLOCK_J])
    rs = rstd_buf.reshape([HC * BLOCK_M])
    out = _gated_branch(
        acc0, x.slice(0, BLOCK_M), nw.slice(0, BLOCK_J), rs.slice(0, BLOCK_M)
    )
    out += _gated_branch(
        acc1,
        x.slice(BLOCK_M, BLOCK_M),
        nw.slice(BLOCK_J, BLOCK_J),
        rs.slice(BLOCK_M, BLOCK_M),
    )
    if HC == 4:
        out += _gated_branch(
            acc2,
            x.slice(2 * BLOCK_M, BLOCK_M),
            nw.slice(2 * BLOCK_J, BLOCK_J),
            rs.slice(2 * BLOCK_M, BLOCK_M),
        )
        out += _gated_branch(
            acc3,
            x.slice(3 * BLOCK_M, BLOCK_M),
            nw.slice(3 * BLOCK_J, BLOCK_J),
            rs.slice(3 * BLOCK_M, BLOCK_M),
        )
    out_buf = ttgl.allocate_shared_memory(dt, [BLOCK_M, BLOCK_J], OUT_SMEM)
    out_buf.store((out * inv_hc).to(dt))
    out_desc = cdna5.tdm.make_tensor_descriptor(
        base=out_ptr + m64 * stride_out + j0,
        shape=(num_rows - m0, BLOCK_J),
        strides=(stride_out, 1),
        block_shape=(BLOCK_M, BLOCK_J),
        layout=OUT_SMEM,
    )
    cdna5.tdm.async_store(out_desc, [0, 0], out_buf)
    cdna5.tdm.async_wait(0)


def launch_down(
    h,
    y,
    g,
    x,
    w_down,
    w_inject,
    norm_weight,
    part,
    ss,
    *,
    hc: int,
    hs: int,
    r: int,
    parts: tuple,
    spb: int,
    pending: bool,
    block_m: int,
    block_k: int,
    num_buffers: int,
):
    """part [rows, hc * spb, rank (+ hc, padded)] and ss [rows, hc * spb]; ``w_inject`` may
    be None. ``parts``: (first column, N1, N2, inject columns) of the programs that share the
    columns; N1 and N2 are widths of WMMA tiles."""
    rows = x.shape[0]
    warps = 8
    _hc_prefill_down_kernel[(triton.cdiv(rows, block_m), hc * spb, len(parts))](
        h,
        y,
        g,
        x,
        w_down,
        w_down if w_inject is None else w_inject,
        norm_weight,
        part,
        ss,
        rows,
        h.stride(0),
        y.stride(0),
        x.stride(0),
        1.0 / hc,
        K=hc * hs,
        HS=hs,
        HC=hc,
        R=r,
        PARTS=parts,
        NI_PAD=_NI_PAD,
        NP=part.shape[2],
        SPB=spb,
        PENDING=pending,
        DIRECT=len(parts) > 1,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        NUM_WARPS=warps,
        num_warps=warps,
    )


def launch_reduce(
    part,
    ss,
    t,
    g,
    rstd,
    eps,
    *,
    hc: int,
    hs: int,
    spb: int,
    block_m: int,
    block_r: int,
):
    """``g`` may be None."""
    rows, r = t.shape
    warps = 4
    _hc_prefill_reduce_kernel[(triton.cdiv(rows, block_m), r // block_r + 1)](
        part,
        ss,
        t,
        part if g is None else g,
        rstd,
        rows,
        rstd.stride(0),
        1.0 / hc,
        eps,
        HC=hc,
        HS=hs,
        R=r,
        NI=0 if g is None else hc,
        NP=part.shape[2],
        SPB=spb,
        BLOCK_M=block_m,
        BLOCK_R=block_r,
        NUM_WARPS=warps,
        num_warps=warps,
    )


def launch_up(
    t,
    w_up,
    x,
    norm_weight,
    rstd,
    out,
    *,
    hc: int,
    hs: int,
    block_m: int,
    block_j: int,
    block_r: int,
    num_buffers: int,
    num_warps: int,
    x_last: bool,
):
    rows, r = t.shape
    _hc_prefill_up_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        t,
        w_up,
        x,
        norm_weight,
        rstd,
        out,
        rows,
        rstd.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        R=r,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=block_r,
        NUM_BUFFERS=num_buffers,
        X_LAST=x_last,
        NUM_WARPS=num_warps,
        num_warps=num_warps,
    )
