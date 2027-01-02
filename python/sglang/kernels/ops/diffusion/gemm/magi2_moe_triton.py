# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 multi-head MoE grouped GEMMs on a block-aligned contiguous layout.

Scatter token rows into expert-sorted 128-row blocks, up GEMM with swiglu7 in
its epilogue, down GEMM, then a weighted fp32 combine. The GEMMs are persistent
with the tile and K loops flattened: K is only head_dim (256), so a tile has two
K steps and a one-tile-per-CTA grid cannot overlap loads with math.

Coverage: bf16 tokens and weights, head_dim a multiple of 64 up to 256 or 512,
2 * intermediate a multiple of 256. The up GEMM runs as a Gluon ping-pong kernel
on sm90, as a warp-specialized Triton kernel on sm100 and for 512-wide heads on
sm90, and with pointer loads on HIP. Operands are bf16 with fp32
accumulation. Base rounds gate and up to bf16 before swiglu7. Preview uses
the fp32 accumulator directly and its sigmoid is
evaluated as ``0.5 * tanh.approx(z / 2) + 0.5`` (one MUFU op), whose ~2^-11
error sits below the bf16 rounding of the intermediate activation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _extra_libdevice
from triton.language.extra.cuda import libdevice

from sglang.kernels.ops.diffusion.common.platform import (
    cuda_device_capability,
    is_cuda_sm,
    is_gfx95_device,
    is_gfx950_device,
    is_hip,
)
from sglang.kernels.ops.diffusion.gemm.magi2_moe_workspace import _hip_scratch


@triton.jit
def _combine_kernel(
    y_ptr,
    pos_ptr,
    w_ptr,
    out_ptr,
    out_stride_t,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + row * TOP_K + k)
        acc += w * tl.load(y_ptr + p * D + d, mask=dm, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row * out_stride_t + d, acc.to(out_ptr.dtype.element_ty), mask=dm
    )


def magi2_moe_combine(y, pos, weights, out, *, base: bool):
    """Reduce expert rows in route order, writing only the live rows of out."""
    rows, width = weights.size(0), y.size(1)
    if (
        not y.is_contiguous()
        or pos.numel() != weights.numel()
        or not pos.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous expert rows and one contiguous position per weight"
        )
    if (
        out.size(0) < rows
        or out.size(1) < width
        or out.stride(1) != 1
        or out.stride(0) < width
    ):
        raise ValueError(
            "MAGI-2 combine needs a contiguous last dimension covering the live output"
        )
    if rows == 0:
        return out
    _combine_kernel[(rows,)](
        y,
        pos,
        weights.float().contiguous(),
        out,
        out.stride(0),
        D=width,
        BLOCK_D=triton.next_power_of_2(width),
        TOP_K=weights.size(1),
        enable_fp_fusion=not base,
        num_warps=1 if base else 4,
    )
    return out


def _alloc(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


_NUM_SMS = None


@triton.jit
def _down_bf16_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(
        h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK]
    )
    wd = tl.make_tensor_descriptor(
        w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK]
    )
    yd = tl.make_tensor_descriptor(
        y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN]
    )
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    ki = -1
    tile = start - NUM_SMS
    pm = 0
    pn = 0
    e = 0
    for _ in tl.range(0, tl.cdiv(tiles - start, NUM_SMS) * KT, flatten=True):
        ki = tl.where(ki == KT - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pm = tile // NT
            pn = tile % NT
            e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        x = hd.load([pm * BM, ki * BK])
        y = wd.load([e * N + pn * BN, ki * BK])
        acc = tl.dot(x, y.T, acc)
        if ki == KT - 1:
            yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))
            acc = tl.zeros([BM, BN], dtype=tl.float32)


@triton.jit
def _sigmoid(alpha, x, FAST_RCP: tl.constexpr):
    one = tl.full(x.shape, 1.0, tl.float32)
    den = one + libdevice.exp(-alpha * x)
    if not FAST_RCP:
        return tl.div_rn(one, den)
    # The correctly rounded division costs a quarter of the Hopper up GEMM. One
    # Newton step gives the same SwiGLU7 bits for every pair of BF16 inputs
    # (test_fast_reciprocal_keeps_every_swiglu7_bit). Scaling keeps the
    # approximate reciprocal in the normal range for very negative gates.
    tiny: tl.constexpr = 2.0**-32
    scale = tl.where(x < -32.0, tiny, 1.0)
    den = tl.minimum(den * scale, 1e30)
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=r,r",
        [den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv = tl.math.fma(inv, tl.math.fma(-den, inv, one), inv)
    # exp overflows below this gate, where the division returns zero.
    return inv * tl.where(x < -52.1, 0.0, scale)


# Blackwell: the same two GEMMs as warp-specialized persistent loops, so a tile's
# epilogue overlaps the next tile's loads and MMAs. The down GEMM keeps the K
# steps and order of the kernel above, so it gives the same bits.
# epilogue overlaps the next tile's loads and MMAs. Same K steps and order as the
# kernels above, so the same bits.
@triton.jit
def _up_swiglu_bf16_ws_kernel(
    a_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    h_ptr,
    m_max,
    num_w_rows,
    alpha,
    limit,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TANH: tl.constexpr = False,
    BASE: tl.constexpr = False,
    FAST_RCP: tl.constexpr = False,
    BASE_SM10X: tl.constexpr = False,
    WS: tl.constexpr = True,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N2 // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    ad = tl.make_tensor_descriptor(
        a_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK]
    )
    wd = tl.make_tensor_descriptor(
        w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK]
    )
    hd = tl.make_tensor_descriptor(
        h_ptr, shape=[m_max, N2 // 2], strides=[N2 // 2, 1], block_shape=[BM, BN // 2]
    )
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=WS):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(
                ad.load([pm * BM, ki * BK]), wd.load([e * N2 + pn * BN, ki * BK]).T, acc
            )
        if BASE_SM10X:
            # Round both linear outputs together. PTX puts gate in the low half.
            gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
            pair = tl.inline_asm_elementwise(
                "cvt.rn.bf16x2.f32 $0, $1, $2;",
                "=r,f,f",
                [up, gate],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            )
            g = (pair << 16).to(tl.float32, bitcast=True)
            u = (pair & -65536).to(tl.float32, bitcast=True)
        else:
            if BASE:
                # Match the two standalone BF16 linear outputs before SwiGLU7.
                acc = acc.to(tl.bfloat16).to(tl.float32)
            g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        if BASE:
            hv = g * _sigmoid(alpha, g, FAST_RCP) * (u + 1.0)
        elif TANH:
            half = 0.5 * g
            th = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=r,r",
                [alpha * half],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            hv = (half * th + half) * (u + 1.0)
        else:
            hv = g * tl.sigmoid(alpha * g) * (u + 1.0)
        hd.store([pm * BM, pn * (BN // 2)], hv.to(h_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_ws_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(
        h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK]
    )
    wd = tl.make_tensor_descriptor(
        w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK]
    )
    yd = tl.make_tensor_descriptor(
        y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN]
    )
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(
                hd.load([pm * BM, ki * BK]), wd.load([e * N + pn * BN, ki * BK]).T, acc
            )
        yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Hopper up GEMM in Gluon: warp-specialized ping-pong. K is only head_dim, so a
# tile's MMAs are short and the swiglu7 epilogue (one MUFU op per output) costs
# a large share of the Triton kernel. Here a CTA keeps one 128-row expert block
# of A in shared memory for all its N tiles; two consumer warpgroups take
# alternate 128-wide N tiles, so one runs its epilogue while the other's MMAs
# run, and a one-warp producer streams the weight tiles. Same operands, same
# fp32 accumulation order per K step and the same epilogue math as the sm100
# kernel.
# --------------------------------------------------------------------------- #
try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _HAS_GLUON = True
except ImportError:  # older Triton
    _HAS_GLUON = False

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout as _BWTensorMemoryLayout,
    )
    from triton.experimental.gluon.language.nvidia.blackwell import (
        allocate_tensor_memory as _bw_allocate_tensor_memory,
    )
    from triton.experimental.gluon.language.nvidia.blackwell import (
        fence_async_shared as _bw_fence_async_shared,
    )
    from triton.experimental.gluon.language.nvidia.blackwell import (
        mbarrier as _bw_mbarrier,
    )
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tcgen05_mma as _bw_tcgen05_mma,
    )
    from triton.experimental.gluon.language.nvidia.blackwell import tma as _bw_tma
    from triton.experimental.gluon.nvidia.blackwell import (
        TensorDescriptor as _BWTensorDescriptor,
    )

    _HAS_GLUON_SM10X = True
except ImportError:  # older Triton without Blackwell Gluon
    _HAS_GLUON_SM10X = False

if _HAS_GLUON or _HAS_GLUON_SM10X:

    @gluon.jit
    def _gl_swiglu7_bf16_exact(g, u, alpha, limit):
        # Round (gate, up) to bf16 in one op, then scale the sigmoid
        # denominator by 2^-32 so rcp.approx.ftz + one Newton step
        # matches IEEE division bit-for-bit across all bf16 pairs.
        p = gl.inline_asm_elementwise(
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,r,r",
            [u, g],
            dtype=gl.int32,
            is_pure=True,
            pack=1,
        )
        g = gl.minimum((p << 16).to(gl.float32, bitcast=True), limit)
        u = gl.minimum(
            gl.maximum((p & -65536).to(gl.float32, bitcast=True), -limit),
            limit,
        )
        scl: gl.constexpr = 2.0**-32
        one = gl.full_like(g, 1.0)
        den = gl.minimum((one + libdevice.exp(-alpha * g)) * scl, 2.0**126)
        inv = gl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            "=r,r",
            [den],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )
        inv = gl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [
                inv,
                gl.inline_asm_elementwise(
                    "fma.rn.f32 $0, $1, $2, $3;",
                    "=r,r,r,r",
                    [-den, inv, one],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                ),
                inv,
            ],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )
        return (g * (inv * scl) * (u + 1.0)).to(gl.bfloat16)


if _HAS_GLUON:

    @gluon.jit
    def _gl_up_load(
        a_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        bi = 0
        it = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            # The A block is reloaded once both consumers are done with all its N tiles.
            mbarrier.wait(a_empty, (bi & 1) ^ 1)
            mbarrier.expect(a_ready, KT * a_desc.block_type.nbytes)
            for ki in gl.static_range(KT):
                tma.async_load(a_desc, [pm * BM, ki * BK], a_ready, a_smem.index(ki))
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for pn in range(NT):
                for ki in gl.static_range(KT):
                    s = it % S
                    mbarrier.wait(b_empty.index(s), ((it // S) & 1) ^ 1)
                    mbarrier.expect(b_ready.index(s), w_desc.block_type.nbytes)
                    tma.async_load(
                        w_desc,
                        [e * N2 + pn * BN, ki * BK],
                        b_ready.index(s),
                        b_smem.index(s),
                    )
                    it += 1
            bi += 1

    @gluon.jit
    def _gl_up_mma(
        h_desc,
        npp_ptr,
        a_smem,
        b_smem,
        epi_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        turn,
        alpha,
        limit,
        CID: gl.constexpr,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
        BASE: gl.constexpr = False,
        WARPS: gl.constexpr = 4,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[WARPS, 1], instr_shape=[16, BN, 16]
        )
        epi = epi_smem.index(CID)
        bi = 0
        tc = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_ready, bi & 1)
            for pn in range(CID, NT, 2):
                it = (bi * NT + pn) * KT
                # Consumers issue their MMAs in turn, so their epilogues interleave.
                mbarrier.wait(turn.index(CID), tc & 1)
                acc = gl.zeros([BM, BN], gl.float32, mma_layout)
                for ki in gl.static_range(KT):
                    s = (it + ki) % S
                    mbarrier.wait(b_ready.index(s), ((it + ki) // S) & 1)
                    acc = warpgroup_mma(
                        a_smem.index(ki),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        is_async=True,
                    )
                    acc = warpgroup_mma_wait(1, deps=[acc])
                    if ki > 0:
                        mbarrier.arrive(b_empty.index((it + ki - 1) % S))
                mbarrier.arrive(turn.index(1 - CID))
                acc = warpgroup_mma_wait(0, deps=[acc])
                mbarrier.arrive(b_empty.index((it + KT - 1) % S))
                tc += 1
                g, u = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
                if BASE:
                    hv = _gl_swiglu7_bf16_exact(g, u, alpha, limit)
                else:
                    g = gl.minimum(g, limit)
                    u = gl.minimum(gl.maximum(u, -limit), limit)
                    half = 0.5 * g
                    th = gl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;",
                        "=r,r",
                        [alpha * half],
                        dtype=gl.float32,
                        is_pure=True,
                        pack=1,
                    )
                    hv = ((half * th + half) * (u + 1.0)).to(gl.bfloat16)
                tma.store_wait(0)
                epi.store(hv)
                fence_async_shared()
                tma.async_store(h_desc, [pm * BM, pn * (BN // 2)], epi)
            mbarrier.arrive(a_empty)
            bi += 1
        tma.store_wait(0)

    @gluon.jit
    def _gl_up_swiglu_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        npp_ptr,
        alpha,
        limit,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
        BASE: gl.constexpr = False,
        WARPS: gl.constexpr = 4,
        REGS: gl.constexpr = 232,
    ):
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(
            gl.bfloat16, [2, BM, BN // 2], h_desc.layout
        )
        a_ready = mbarrier.allocate_mbarrier()
        a_empty = mbarrier.allocate_mbarrier()
        b_ready = mbarrier.allocate_mbarrier(batch=S)
        b_empty = mbarrier.allocate_mbarrier(batch=S)
        turn = mbarrier.allocate_mbarrier(batch=2)
        mbarrier.init(a_ready, count=1)
        mbarrier.init(a_empty, count=2)
        for i in gl.static_range(2):
            mbarrier.init(turn.index(i), count=1)
        for i in gl.static_range(S):
            mbarrier.init(b_ready.index(i), count=1)
            mbarrier.init(b_empty.index(i), count=1)
        mbarrier.arrive(turn.index(0))
        gl.warp_specialize(
            [
                (
                    _gl_up_mma,
                    (
                        h_desc,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        epi_smem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        turn,
                        alpha,
                        limit,
                        0,
                        NUM_SMS,
                        N2,
                        BM,
                        BN,
                        KT,
                        S,
                        BASE,
                        WARPS,
                    ),
                ),
                (
                    _gl_up_mma,
                    (
                        h_desc,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        epi_smem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        turn,
                        alpha,
                        limit,
                        1,
                        NUM_SMS,
                        N2,
                        BM,
                        BN,
                        KT,
                        S,
                        BASE,
                        WARPS,
                    ),
                ),
                (
                    _gl_up_load,
                    (
                        a_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        NUM_SMS,
                        N2,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                    ),
                ),
            ],
            [WARPS, 1],
            [REGS, 40],
        )


_GL_BN, _GL_BK, _GL_STAGES = 128, 64, 8
_GL_DN_BN, _GL_DN_STAGES = 128, 4

if _HAS_GLUON:

    @gluon.jit
    def _gl_dn_load(
        h_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b0_smem,
        b1_smem,
        ready,
        empty,
        NUM_SMS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT2: gl.constexpr = N // (2 * BN)
        tiles = nblk * NT2
        it = 0
        for tile in range(gl.program_id(0), tiles, NUM_SMS):
            pm = tile // NT2
            pn2 = tile % NT2
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for ki in range(KT):
                s = it % S
                mbarrier.wait(empty.index(s), ((it // S) & 1) ^ 1)
                mbarrier.expect(
                    ready.index(s),
                    h_desc.block_type.nbytes + 2 * w_desc.block_type.nbytes,
                )
                tma.async_load(
                    h_desc, [pm * BM, ki * BK], ready.index(s), a_smem.index(s)
                )
                tma.async_load(
                    w_desc,
                    [e * N + (2 * pn2) * BN, ki * BK],
                    ready.index(s),
                    b0_smem.index(s),
                )
                tma.async_load(
                    w_desc,
                    [e * N + (2 * pn2 + 1) * BN, ki * BK],
                    ready.index(s),
                    b1_smem.index(s),
                )
                it += 1

    @gluon.jit
    def _gl_dn_mma(
        y_desc,
        npp_ptr,
        a_smem,
        b_smem,
        epi_smem,
        ready,
        empty,
        CID: gl.constexpr,
        NUM_SMS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT2: gl.constexpr = N // (2 * BN)
        tiles = nblk * NT2
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16]
        )
        epi = epi_smem.index(CID)
        it = 0
        for tile in range(gl.program_id(0), tiles, NUM_SMS):
            pm = tile // NT2
            pn2 = tile % NT2
            acc = gl.zeros([BM, BN], gl.float32, mma_layout)
            s = it % S
            mbarrier.wait(ready.index(s), (it // S) & 1)
            acc = warpgroup_mma(
                a_smem.index(s),
                b_smem.index(s).permute((1, 0)),
                acc,
                use_acc=False,
                is_async=True,
            )
            acc = warpgroup_mma_wait(1, deps=[acc])
            prev_s = s
            it += 1
            for ki in range(1, KT):
                s = it % S
                mbarrier.wait(ready.index(s), (it // S) & 1)
                acc = warpgroup_mma(
                    a_smem.index(s),
                    b_smem.index(s).permute((1, 0)),
                    acc,
                    use_acc=True,
                    is_async=True,
                )
                acc = warpgroup_mma_wait(1, deps=[acc])
                mbarrier.arrive(empty.index(prev_s))
                prev_s = s
                it += 1
            acc = warpgroup_mma_wait(0, deps=[acc])
            mbarrier.arrive(empty.index(prev_s))
            col0 = (2 * pn2 + CID) * BN
            out_bf16 = acc.to(gl.bfloat16)
            lo, hi = gl.split(
                gl.permute(gl.reshape(out_bf16, [BM, 2, BN // 2]), (0, 2, 1))
            )
            tma.store_wait(0)
            epi.store(lo)
            fence_async_shared()
            tma.async_store(y_desc, [pm * BM, col0], epi)
            tma.store_wait(0)
            epi.store(hi)
            fence_async_shared()
            tma.async_store(y_desc, [pm * BM, col0 + BN // 2], epi)
        tma.store_wait(0)

    @gluon.jit
    def _gl_dn_kernel(
        h_desc,
        w_desc,
        y_desc,
        blk_e_ptr,
        npp_ptr,
        NUM_SMS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        # 9-warp cooperative N-split (BM=128, 2xBN=256, BK=64, S=4):
        # 4 * (16 + 16 + 16) KB pipeline + 2 * 16 KB epilogue = 224 KB <= 227 KB.
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BM, BK], h_desc.layout)
        b0_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        b1_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(
            gl.bfloat16, [2, BM, BN // 2], y_desc.layout
        )
        ready = mbarrier.allocate_mbarrier(batch=S)
        empty = mbarrier.allocate_mbarrier(batch=S)
        for i in gl.static_range(S):
            mbarrier.init(ready.index(i), count=1)
            mbarrier.init(empty.index(i), count=2)
        gl.warp_specialize(
            [
                (
                    _gl_dn_mma,
                    (
                        y_desc,
                        npp_ptr,
                        a_smem,
                        b0_smem,
                        epi_smem,
                        ready,
                        empty,
                        0,
                        NUM_SMS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                    ),
                ),
                (
                    _gl_dn_mma,
                    (
                        y_desc,
                        npp_ptr,
                        a_smem,
                        b1_smem,
                        epi_smem,
                        ready,
                        empty,
                        1,
                        NUM_SMS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                    ),
                ),
                (
                    _gl_dn_load,
                    (
                        h_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b0_smem,
                        b1_smem,
                        ready,
                        empty,
                        NUM_SMS,
                        N,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                    ),
                ),
            ],
            [4, 1],
            [232, 40],
        )


def _gluon_dn_ok(h, w2, bm):
    k, n = h.shape[1], w2.shape[1]
    return (
        _HAS_GLUON
        and bm == 128
        and h.is_cuda
        and is_cuda_sm(9, h.device)
        and k >= _GL_BK
        and k % _GL_BK == 0
        and n % (2 * _GL_DN_BN) == 0
    )


def _gluon_dn(h, w2, blk_e, npp, y, bm):
    k, n = h.shape[1], w2.shape[1]
    lay = gl.NVMMASharedLayout.get_default_for
    hd = TensorDescriptor.from_tensor(h, [bm, _GL_BK], lay([bm, _GL_BK], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(
        w2.view(-1, k), [_GL_DN_BN, _GL_BK], lay([_GL_DN_BN, _GL_BK], gl.bfloat16)
    )
    yd = TensorDescriptor.from_tensor(
        y, [bm, _GL_DN_BN // 2], lay([bm, _GL_DN_BN // 2], gl.bfloat16)
    )
    _gl_dn_kernel[(_NUM_SMS,)](
        hd,
        wd,
        yd,
        blk_e,
        npp,
        NUM_SMS=_NUM_SMS,
        N=n,
        BM=bm,
        BN=_GL_DN_BN,
        BK=_GL_BK,
        KT=k // _GL_BK,
        S=_GL_DN_STAGES,
        num_warps=4,
    )


def _gluon_up_ok(a, w13, bm):
    k, n2 = a.shape[1], w13.shape[1]
    return (
        _HAS_GLUON
        and bm == 128
        and a.is_cuda
        and is_cuda_sm(9, a.device)
        # A block resident: K // 64 tiles of 16 KB next to a 128 KB (K <= 256)
        # or 64 KB (K == 512, S = 4) weight ring, fitting inside 228 KB SMEM.
        and k % _GL_BK == 0
        and (k <= 256 or k == 512)
        and n2 % (2 * _GL_BN) == 0
    )


def _gluon_up(a, w13, blk_e, npp, h, alpha, limit, bm, base=False):
    k, n2 = a.shape[1], w13.shape[1]
    stages = 4 if k == 512 else _GL_STAGES
    warps = 8 if k == 512 else 4
    regs = 112 if k == 512 else 232
    lay = gl.NVMMASharedLayout.get_default_for
    ad = TensorDescriptor.from_tensor(a, [bm, _GL_BK], lay([bm, _GL_BK], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(
        w13.view(-1, k), [_GL_BN, _GL_BK], lay([_GL_BN, _GL_BK], gl.bfloat16)
    )
    hd = TensorDescriptor.from_tensor(
        h, [bm, _GL_BN // 2], lay([bm, _GL_BN // 2], gl.bfloat16)
    )
    _gl_up_swiglu_kernel[(_NUM_SMS,)](
        ad,
        wd,
        hd,
        blk_e,
        npp,
        alpha,
        limit,
        NUM_SMS=_NUM_SMS,
        N2=n2,
        BM=bm,
        BN=_GL_BN,
        BK=_GL_BK,
        KT=k // _GL_BK,
        S=stages,
        BASE=base,
        WARPS=warps,
        REGS=regs,
        num_warps=warps,
    )


if _HAS_GLUON_SM10X:
    # Blackwell (SM100/SM103) true 2-CTA (cta_group::2) persistent warp-specialized
    # Gluon grouped GEMMs with BM=256, BN=256 and double-buffered 2-CTA TMEM:
    # - Up GEMM keeps the entire [256, 512] A block resident in SMEM across all 16
    #   N-tiles (zero A reloads across N), fusing exact 0-ULP BF16 SwiGLU7 or FP8
    #   per-row-scaled SwiGLU7 + x8 E4M3 quantization.
    # - Down GEMM double-buffers [2, 256, 256] FP32 accumulators in TMEM across
    #   K=2048 for both FP8 and 0-ULP BF16.

    @gluon.jit
    def _sm10x_up2_load(
        a_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
        A_BYTES: gl.constexpr,
        B_BYTES: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        it = 0
        bi = 0
        for pm in range(gl.program_id(0), nblk, CLUSTERS):
            _bw_mbarrier.wait(a_empty, (bi & 1) ^ 1)
            _bw_mbarrier.expect(a_ready, A_BYTES)
            m0 = pm * BM
            for ki in gl.static_range(KT):
                _bw_tma.async_load(a_desc, [m0, ki * BK], a_ready, a_smem.index(ki))
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            eb = e * N
            for pn in range(NT):
                wi = eb + pn * BN
                for ki in gl.static_range(KT):
                    s = it % S
                    _bw_mbarrier.wait(b_empty.index(s), ((it // S) & 1) ^ 1)
                    _bw_mbarrier.expect(b_ready.index(s), B_BYTES)
                    _bw_tma.async_load(
                        w_desc, [wi, ki * BK], b_ready.index(s), b_smem.index(s)
                    )
                    it += 1
            bi += 1

    @gluon.jit
    def _sm10x_up2_mma(
        npp_ptr,
        a_smem,
        b_smem,
        acc_tmem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        acc_ready,
        acc_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        it = 0
        ti = 0
        bi = 0
        for pm in range(gl.program_id(0), nblk, CLUSTERS):
            _bw_mbarrier.wait(a_ready, bi & 1)
            for pn in range(NT):
                buf = ti & 1
                _bw_mbarrier.wait(acc_empty.index(buf), ((ti >> 1) & 1) ^ 1)
                acc = acc_tmem.index(buf)
                for ki in gl.static_range(KT):
                    s = it % S
                    _bw_mbarrier.wait(b_ready.index(s), (it // S) & 1)
                    if ki == KT - 1:
                        if pn == NT - 1:
                            _bw_tcgen05_mma(
                                a_smem.index(ki),
                                b_smem.index(s).permute((1, 0)),
                                acc,
                                use_acc=(ki > 0),
                                mbarriers=[
                                    b_empty.index(s),
                                    acc_ready.index(buf),
                                    a_empty,
                                ],
                            )
                        else:
                            _bw_tcgen05_mma(
                                a_smem.index(ki),
                                b_smem.index(s).permute((1, 0)),
                                acc,
                                use_acc=(ki > 0),
                                mbarriers=[b_empty.index(s), acc_ready.index(buf)],
                            )
                    else:
                        _bw_tcgen05_mma(
                            a_smem.index(ki),
                            b_smem.index(s).permute((1, 0)),
                            acc,
                            use_acc=(ki > 0),
                            mbarriers=[b_empty.index(s)],
                        )
                    it += 1
                ti += 1
            bi += 1

    @gluon.jit
    def _sm10x_up2_epi_fp8(
        h_desc,
        blk_e_ptr,
        npp_ptr,
        scale_ptr,
        acc_tmem,
        epi_smem,
        acc_ready,
        acc_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        ti = 0
        for pm in range(gl.program_id(0), nblk, CLUSTERS):
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            eb = e * N
            m0 = pm * BM
            for pn in range(NT):
                buf = ti & 1
                _bw_mbarrier.wait(acc_ready.index(buf), (ti >> 1) & 1)
                acc = acc_tmem.index(buf).load()
                _bw_mbarrier.arrive(acc_empty.index(buf), count=1)
                col_layout: gl.constexpr = gl.SliceLayout(0, acc.type.layout)
                sc = gl.load(
                    scale_ptr + eb + pn * BN + gl.arange(0, BN, layout=col_layout)
                )
                gate, up = gl.split(
                    gl.reshape(acc * (sc[None, :] * (1.0 / 16.0)), [BM, BN // 2, 2])
                )
                gate = gl.minimum(gate, 7.0)
                up = gl.maximum(-7.0, gl.minimum(7.0, up))
                th = gl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;",
                    "=r,r",
                    [gate * (1.702 * 0.5)],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                )
                hv = ((gate * gl.fma(4.0, th, 4.0)) * (up + 1.0)).to(gl.float8e4nv)
                _bw_tma.store_wait(1)
                es = epi_smem.index(buf)
                es.store(hv)
                _bw_fence_async_shared()
                _bw_tma.async_store(h_desc, [m0, pn * (BN // 2)], es)
                ti += 1
        _bw_tma.store_wait(0)

    @gluon.jit
    def _sm10x_up2_epi_bf16(
        h_desc,
        npp_ptr,
        acc_tmem,
        epi_smem,
        acc_ready,
        acc_empty,
        alpha,
        limit,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        ti = 0
        for pm in range(gl.program_id(0), nblk, CLUSTERS):
            m0 = pm * BM
            for pn in range(NT):
                buf = ti & 1
                _bw_mbarrier.wait(acc_ready.index(buf), (ti >> 1) & 1)
                acc = acc_tmem.index(buf).load()
                _bw_mbarrier.arrive(acc_empty.index(buf), count=1)
                g, u = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
                hv = _gl_swiglu7_bf16_exact(g, u, alpha, limit)
                _bw_tma.store_wait(0)
                epi_smem.store(hv)
                _bw_fence_async_shared()
                _bw_tma.async_store(h_desc, [m0, pn * (BN // 2)], epi_smem)
                ti += 1
        _bw_tma.store_wait(0)

    @gluon.jit
    def _gl_sm10x_up_2cta_fp8_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        npp_ptr,
        scale_ptr,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.float8e4nv, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.float8e4nv, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(
            gl.float8e4nv, [2, BM, BN // 2], h_desc.layout
        )
        tmem_lay: gl.constexpr = _BWTensorMemoryLayout(
            block=(128, BN), col_stride=1, cga_layout=[[1, 0]], two_ctas=True
        )
        acc_tmem = _bw_allocate_tensor_memory(gl.float32, [2, BM, BN], tmem_lay)
        a_ready = _bw_mbarrier.allocate_mbarrier(two_ctas=True)
        a_empty = _bw_mbarrier.allocate_mbarrier(two_ctas=False)
        b_ready = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=True)
        b_empty = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=False)
        acc_ready = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=False)
        acc_empty = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
        _bw_mbarrier.init(a_ready, count=1)
        _bw_mbarrier.init(a_empty, count=1)
        for i in gl.static_range(S):
            _bw_mbarrier.init(b_ready.index(i), count=1)
            _bw_mbarrier.init(b_empty.index(i), count=1)
        for i in gl.static_range(2):
            _bw_mbarrier.init(acc_ready.index(i), count=1)
            _bw_mbarrier.init(acc_empty.index(i), count=1)
        A_BYTES: gl.constexpr = KT * (BM // 2) * BK
        B_BYTES: gl.constexpr = (BN // 2) * BK
        gl.warp_specialize(
            [
                (
                    _sm10x_up2_epi_fp8,
                    (
                        h_desc,
                        blk_e_ptr,
                        npp_ptr,
                        scale_ptr,
                        acc_tmem,
                        epi_smem,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                    ),
                ),
                (
                    _sm10x_up2_mma,
                    (
                        npp_ptr,
                        a_smem,
                        b_smem,
                        acc_tmem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                    ),
                ),
                (
                    _sm10x_up2_load,
                    (
                        a_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                        A_BYTES,
                        B_BYTES,
                    ),
                ),
            ],
            [1, 1],
            [32, 32],
        )

    @gluon.jit
    def _gl_sm10x_up_2cta_bf16_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        npp_ptr,
        alpha,
        limit,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, BN // 2], h_desc.layout)
        tmem_lay: gl.constexpr = _BWTensorMemoryLayout(
            block=(128, BN), col_stride=1, cga_layout=[[1, 0]], two_ctas=True
        )
        acc_tmem = _bw_allocate_tensor_memory(gl.float32, [2, BM, BN], tmem_lay)
        a_ready = _bw_mbarrier.allocate_mbarrier(two_ctas=True)
        a_empty = _bw_mbarrier.allocate_mbarrier(two_ctas=False)
        b_ready = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=True)
        b_empty = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=False)
        acc_ready = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=False)
        acc_empty = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
        _bw_mbarrier.init(a_ready, count=1)
        _bw_mbarrier.init(a_empty, count=1)
        for i in gl.static_range(S):
            _bw_mbarrier.init(b_ready.index(i), count=1)
            _bw_mbarrier.init(b_empty.index(i), count=1)
        for i in gl.static_range(2):
            _bw_mbarrier.init(acc_ready.index(i), count=1)
            _bw_mbarrier.init(acc_empty.index(i), count=1)
        A_BYTES: gl.constexpr = KT * (BM // 2) * BK * 2
        B_BYTES: gl.constexpr = (BN // 2) * BK * 2
        gl.warp_specialize(
            [
                (
                    _sm10x_up2_epi_bf16,
                    (
                        h_desc,
                        npp_ptr,
                        acc_tmem,
                        epi_smem,
                        acc_ready,
                        acc_empty,
                        alpha,
                        limit,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                    ),
                ),
                (
                    _sm10x_up2_mma,
                    (
                        npp_ptr,
                        a_smem,
                        b_smem,
                        acc_tmem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                    ),
                ),
                (
                    _sm10x_up2_load,
                    (
                        a_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        a_ready,
                        a_empty,
                        b_ready,
                        b_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                        A_BYTES,
                        B_BYTES,
                    ),
                ),
            ],
            [1, 1],
            [32, 32],
        )

    @gluon.jit
    def _sm10x_dn2_load(
        h_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        ab_ready,
        ab_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
        BYTES: gl.constexpr,
        PN_INNER: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        it = 0
        if PN_INNER:
            for pm in range(gl.program_id(0), nblk, CLUSTERS):
                e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
                m0 = pm * BM
                for pn in range(NT):
                    wi = e * N + pn * BN
                    for ki in range(KT):
                        s = it % S
                        _bw_mbarrier.wait(ab_empty.index(s), ((it // S) & 1) ^ 1)
                        _bw_mbarrier.expect(ab_ready.index(s), BYTES)
                        _bw_tma.async_load(
                            h_desc, [m0, ki * BK], ab_ready.index(s), a_smem.index(s)
                        )
                        _bw_tma.async_load(
                            w_desc, [wi, ki * BK], ab_ready.index(s), b_smem.index(s)
                        )
                        it += 1
        else:
            tiles = nblk * NT
            for tile in range(gl.program_id(0), tiles, CLUSTERS):
                pm = tile // NT
                pn = tile % NT
                e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
                wi = e * N + pn * BN
                m0 = pm * BM
                for ki in range(KT):
                    s = it % S
                    _bw_mbarrier.wait(ab_empty.index(s), ((it // S) & 1) ^ 1)
                    _bw_mbarrier.expect(ab_ready.index(s), BYTES)
                    _bw_tma.async_load(
                        h_desc, [m0, ki * BK], ab_ready.index(s), a_smem.index(s)
                    )
                    _bw_tma.async_load(
                        w_desc, [wi, ki * BK], ab_ready.index(s), b_smem.index(s)
                    )
                    it += 1

    @gluon.jit
    def _sm10x_dn2_mma(
        npp_ptr,
        a_smem,
        b_smem,
        acc_tmem,
        ab_ready,
        ab_empty,
        acc_ready,
        acc_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
        PN_INNER: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        pid = gl.program_id(0)
        if PN_INNER:
            nt = ((nblk - pid + CLUSTERS - 1) // CLUSTERS) * NT if pid < nblk else 0
        else:
            tiles = nblk * NT
            nt = (tiles - pid + CLUSTERS - 1) // CLUSTERS if pid < tiles else 0
        it = 0
        for ti in range(nt):
            buf = ti & 1
            _bw_mbarrier.wait(acc_empty.index(buf), ((ti >> 1) & 1) ^ 1)
            acc = acc_tmem.index(buf)
            for ki in range(KT):
                s = it % S
                _bw_mbarrier.wait(ab_ready.index(s), (it // S) & 1)
                if ki == KT - 1:
                    _bw_tcgen05_mma(
                        a_smem.index(s),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        use_acc=(ki > 0),
                        mbarriers=[ab_empty.index(s), acc_ready.index(buf)],
                    )
                else:
                    _bw_tcgen05_mma(
                        a_smem.index(s),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        use_acc=(ki > 0),
                        mbarriers=[ab_empty.index(s)],
                    )
                it += 1

    @gluon.jit
    def _sm10x_dn2_epi_fp8(
        y_desc,
        blk_e_ptr,
        npp_ptr,
        scale_ptr,
        acc_tmem,
        epi_smem,
        acc_ready,
        acc_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        ti = 0
        for pm in range(gl.program_id(0), nblk, CLUSTERS):
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for pn in range(NT):
                buf = ti & 1
                _bw_mbarrier.wait(acc_ready.index(buf), (ti >> 1) & 1)
                acc = acc_tmem.index(buf).load()
                _bw_mbarrier.arrive(acc_empty.index(buf), count=1)
                col_layout: gl.constexpr = gl.SliceLayout(0, acc.type.layout)
                sc = gl.load(
                    scale_ptr + e * N + pn * BN + gl.arange(0, BN, layout=col_layout)
                )
                out_v = (acc * (sc[None, :] * (1.0 / 8.0))).to(gl.bfloat16)
                _bw_tma.store_wait(0)
                epi_smem.store(out_v)
                _bw_fence_async_shared()
                _bw_tma.async_store(y_desc, [pm * BM, pn * BN], epi_smem)
                ti += 1
        _bw_tma.store_wait(0)

    @gluon.jit
    def _sm10x_dn2_epi_bf16(
        y_desc,
        npp_ptr,
        acc_tmem,
        epi_smem,
        acc_ready,
        acc_empty,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N // BN
        tiles = nblk * NT
        ti = 0
        for tile in range(gl.program_id(0), tiles, CLUSTERS):
            pm = tile // NT
            pn = tile % NT
            buf = ti & 1
            _bw_mbarrier.wait(acc_ready.index(buf), (ti >> 1) & 1)
            acc = acc_tmem.index(buf).load()
            _bw_mbarrier.arrive(acc_empty.index(buf), count=1)
            _bw_tma.store_wait(0)
            epi_smem.store(acc.to(gl.bfloat16))
            _bw_fence_async_shared()
            _bw_tma.async_store(y_desc, [pm * BM, pn * BN], epi_smem)
            ti += 1
        _bw_tma.store_wait(0)

    @gluon.jit
    def _gl_sm10x_dn_2cta_fp8_kernel(
        h_desc,
        w_desc,
        y_desc,
        blk_e_ptr,
        npp_ptr,
        scale_ptr,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.float8e4nv, [S, BM, BK], h_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.float8e4nv, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, BN], y_desc.layout)
        tmem_lay: gl.constexpr = _BWTensorMemoryLayout(
            block=(128, BN), col_stride=1, cga_layout=[[1, 0]], two_ctas=True
        )
        acc_tmem = _bw_allocate_tensor_memory(gl.float32, [2, BM, BN], tmem_lay)
        ab_ready = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=True)
        ab_empty = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=False)
        acc_ready = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=False)
        acc_empty = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
        for i in gl.static_range(S):
            _bw_mbarrier.init(ab_ready.index(i), count=1)
            _bw_mbarrier.init(ab_empty.index(i), count=1)
        for i in gl.static_range(2):
            _bw_mbarrier.init(acc_ready.index(i), count=1)
            _bw_mbarrier.init(acc_empty.index(i), count=1)
        BYTES: gl.constexpr = (BM // 2) * BK + (BN // 2) * BK
        gl.warp_specialize(
            [
                (
                    _sm10x_dn2_epi_fp8,
                    (
                        y_desc,
                        blk_e_ptr,
                        npp_ptr,
                        scale_ptr,
                        acc_tmem,
                        epi_smem,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                    ),
                ),
                (
                    _sm10x_dn2_mma,
                    (
                        npp_ptr,
                        a_smem,
                        b_smem,
                        acc_tmem,
                        ab_ready,
                        ab_empty,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                        True,
                    ),
                ),
                (
                    _sm10x_dn2_load,
                    (
                        h_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        ab_ready,
                        ab_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                        BYTES,
                        True,
                    ),
                ),
            ],
            [1, 1],
            [32, 32],
        )

    @gluon.jit
    def _gl_sm10x_dn_2cta_bf16_kernel(
        h_desc,
        w_desc,
        y_desc,
        blk_e_ptr,
        npp_ptr,
        CLUSTERS: gl.constexpr,
        N: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BM, BK], h_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, BN], y_desc.layout)
        tmem_lay: gl.constexpr = _BWTensorMemoryLayout(
            block=(128, BN), col_stride=1, cga_layout=[[1, 0]], two_ctas=True
        )
        acc_tmem = _bw_allocate_tensor_memory(gl.float32, [2, BM, BN], tmem_lay)
        ab_ready = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=True)
        ab_empty = _bw_mbarrier.allocate_mbarrier(batch=S, two_ctas=False)
        acc_ready = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=False)
        acc_empty = _bw_mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
        for i in gl.static_range(S):
            _bw_mbarrier.init(ab_ready.index(i), count=1)
            _bw_mbarrier.init(ab_empty.index(i), count=1)
        for i in gl.static_range(2):
            _bw_mbarrier.init(acc_ready.index(i), count=1)
            _bw_mbarrier.init(acc_empty.index(i), count=1)
        BYTES: gl.constexpr = ((BM // 2) * BK + (BN // 2) * BK) * 2
        gl.warp_specialize(
            [
                (
                    _sm10x_dn2_epi_bf16,
                    (
                        y_desc,
                        npp_ptr,
                        acc_tmem,
                        epi_smem,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                    ),
                ),
                (
                    _sm10x_dn2_mma,
                    (
                        npp_ptr,
                        a_smem,
                        b_smem,
                        acc_tmem,
                        ab_ready,
                        ab_empty,
                        acc_ready,
                        acc_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        KT,
                        S,
                        False,
                    ),
                ),
                (
                    _sm10x_dn2_load,
                    (
                        h_desc,
                        w_desc,
                        blk_e_ptr,
                        npp_ptr,
                        a_smem,
                        b_smem,
                        ab_ready,
                        ab_empty,
                        CLUSTERS,
                        N,
                        BM,
                        BN,
                        BK,
                        KT,
                        S,
                        BYTES,
                        False,
                    ),
                ),
            ],
            [1, 1],
            [32, 32],
        )


def _gluon_sm10x_2cta_bf16(a, blk_e, npp, h, y, w13, w2, alpha, limit):
    clusters = max(1, _NUM_SMS // 2)
    lay = gl.NVMMASharedLayout.get_default_for
    d = a.shape[1]
    n2 = w13.shape[1]
    inter = n2 // 2
    ad = _BWTensorDescriptor.from_tensor(
        a, [256, 64], lay([256, 64], gl.bfloat16, cga_layout=[[1, 0]])
    )
    wd1 = _BWTensorDescriptor.from_tensor(
        w13.contiguous().view(-1, d),
        [256, 64],
        lay([256, 64], gl.bfloat16, cga_layout=[[1, 0]]),
    )
    hd_u = _BWTensorDescriptor.from_tensor(
        h, [256, 128], lay([256, 128], gl.bfloat16, cga_layout=[[1, 0]])
    )
    _gl_sm10x_up_2cta_bf16_kernel[(clusters,)](
        ad,
        wd1,
        hd_u,
        blk_e,
        npp,
        alpha,
        limit,
        CLUSTERS=clusters,
        N=n2,
        BM=256,
        BN=256,
        BK=64,
        KT=d // 64,
        S=4,
        num_warps=8,
        num_ctas=2,
    )
    hd_d = _BWTensorDescriptor.from_tensor(
        h, [256, 64], lay([256, 64], gl.bfloat16, cga_layout=[[1, 0]])
    )
    wd2 = _BWTensorDescriptor.from_tensor(
        w2.contiguous().view(-1, inter),
        [256, 64],
        lay([256, 64], gl.bfloat16, cga_layout=[[1, 0]]),
    )
    yd = _BWTensorDescriptor.from_tensor(
        y, [256, 256], lay([256, 256], gl.bfloat16, cga_layout=[[1, 0]])
    )
    _gl_sm10x_dn_2cta_bf16_kernel[(clusters,)](
        hd_d,
        wd2,
        yd,
        blk_e,
        npp,
        CLUSTERS=clusters,
        N=d,
        BM=256,
        BN=256,
        BK=64,
        KT=inter // 64,
        S=5,
        num_warps=8,
        num_ctas=2,
    )


def _gluon_sm10x_2cta_fp8(a_part, blk_e, npp, h_part, y_part, w13_q, w13_s, w2_q, w2_s):
    clusters = max(1, _NUM_SMS // 2)
    lay = gl.NVMMASharedLayout.get_default_for
    ad = _BWTensorDescriptor.from_tensor(
        a_part, [256, 128], lay([256, 128], gl.float8e4nv, cga_layout=[[1, 0]])
    )
    wd1 = _BWTensorDescriptor.from_tensor(
        w13_q.view(-1, 512),
        [256, 128],
        lay([256, 128], gl.float8e4nv, cga_layout=[[1, 0]]),
    )
    hd = _BWTensorDescriptor.from_tensor(
        h_part, [256, 128], lay([256, 128], gl.float8e4nv, cga_layout=[[1, 0]])
    )
    _gl_sm10x_up_2cta_fp8_kernel[(clusters,)](
        ad,
        wd1,
        hd,
        blk_e,
        npp,
        w13_s,
        CLUSTERS=clusters,
        N=4096,
        BM=256,
        BN=256,
        BK=128,
        KT=4,
        S=6,
        num_warps=16,
        num_ctas=2,
    )
    wd2 = _BWTensorDescriptor.from_tensor(
        w2_q.view(-1, 2048),
        [256, 128],
        lay([256, 128], gl.float8e4nv, cga_layout=[[1, 0]]),
    )
    yd = _BWTensorDescriptor.from_tensor(
        y_part, [256, 256], lay([256, 256], gl.bfloat16, cga_layout=[[1, 0]])
    )
    _gl_sm10x_dn_2cta_fp8_kernel[(clusters,)](
        hd,
        wd2,
        yd,
        blk_e,
        npp,
        w2_s,
        CLUSTERS=clusters,
        N=512,
        BM=256,
        BN=256,
        BK=128,
        KT=16,
        S=5,
        num_warps=8,
        num_ctas=2,
    )


@triton.jit
def _expert_ranks_kernel(ids, ranks, counts, n, id_offset, BLOCK: tl.constexpr):
    # Keep the original fp32 router and assign unique slots on device.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + i, mask=i < n, other=id_offset) - id_offset
    rank = tl.atomic_add(counts + expert, 1, mask=i < n, sem="relaxed")
    tl.store(ranks + i, rank, mask=i < n)


@triton.jit
def _align_scan_kernel(
    cnt_ptr, off_ptr, npp_ptr, E, BM: tl.constexpr, BLOCK: tl.constexpr
):
    e = tl.arange(0, BLOCK)
    c = tl.load(cnt_ptr + e, mask=e < E, other=0)
    p = (c + BM - 1) // BM * BM
    incl = tl.cumsum(p, 0)
    tl.store(off_ptr + e, incl - p, mask=e < E)
    tl.store(npp_ptr, tl.sum(p, 0))


@triton.jit
def _scatter_bf16_kernel(
    tok_ptr,
    ids_ptr,
    rank_ptr,
    off_ptr,
    a_ptr,
    pos_ptr,
    blk_e_ptr,
    n_rows,
    tok_stride_t,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
    W8A8: tl.constexpr = False,
    row_scale=None,
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    m = rm[:, None] & dm[None, :]
    x = tl.load(tok_ptr + r[:, None] * tok_stride_t + d[None, :], mask=m, other=0.0)
    if row_scale is not None:
        # Quantize each token once before replicating it to all top-k slots.
        x = x.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), axis=1) / 448.0, 1e-12)
        x = x * (1.0 / scale)[:, None]
        x = tl.minimum(tl.maximum(x, -448.0), 448.0).to(tl.float8e4nv)
    elif W8A8:
        # Fuse the static E4M3 conversion before replicating a row to all slots.
        x = tl.maximum(-448.0, tl.minimum(448.0, x.to(tl.float32) * 16.0)).to(
            a_ptr.dtype.element_ty
        )
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rk = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        dest = tl.load(off_ptr + e, mask=rm, other=0) + rk
        tl.store(a_ptr + dest.to(tl.int64)[:, None] * D + d[None, :], x, mask=m)
        if row_scale is not None:
            tl.store(row_scale + dest, scale, mask=rm)
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        # Every block of an expert starts at a rank divisible by BM.
        tl.store(blk_e_ptr + dest // BM, e.to(tl.int32), mask=rm & (rk % BM == 0))


def _init_sms(dev):
    global _NUM_SMS
    triton.set_allocator(_alloc)
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(dev).multi_processor_count


def magi2_moe_ranked_supported(
    device: torch.device, head_dim: int, intermediate_size: int
) -> bool:
    """Whether ``magi2_moe_bf16_ranked`` supports this device and shape:
    Gluon (or warp-specialized TMA at 512) on SM90, warp-specialized TMA on SM100,
    or exact-offset XCD-swizzled Triton on ROCm/HIP."""
    if device.type != "cuda" or head_dim < 64 or head_dim % 64:
        return False
    if is_hip():
        return intermediate_size >= 64 and (2 * intermediate_size) % 128 == 0
    if (
        torch.version.cuda is None
        or (head_dim > 256 and head_dim != 512)
        or (2 * intermediate_size) % 256
    ):
        return False
    if is_cuda_sm(9, device):
        return head_dim == 512 or _HAS_GLUON
    return is_cuda_sm(10, device)


def _bf16_scratch(workspace, name, rows, cols, device):
    if workspace is None:
        return torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
    buf = workspace.get(name)
    if (
        buf is None
        or buf.dtype != torch.bfloat16
        or buf.ndim != 2
        or buf.size(0) < rows
        or buf.size(1) != cols
        or buf.device != device
    ):
        buf = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
        workspace[name] = buf
    return buf[:rows]


def _i32_scratch(workspace, name, size, device):
    if workspace is None:
        return torch.empty((size,), dtype=torch.int32, device=device)
    buf = workspace.get(name)
    if (
        buf is None
        or buf.dtype != torch.int32
        or buf.numel() < size
        or buf.device != device
    ):
        buf = torch.empty((size,), dtype=torch.int32, device=device)
        workspace[name] = buf
    return buf[:size]


def _f32_scratch(workspace, name, size, device):
    if workspace is None:
        return torch.empty((size,), dtype=torch.float32, device=device)
    buf = workspace.get(name)
    if (
        buf is None
        or buf.dtype != torch.float32
        or buf.numel() < size
        or buf.device != device
    ):
        buf = torch.empty((size,), dtype=torch.float32, device=device)
        workspace[name] = buf
    return buf[:size]


def _grouped_experts(
    a,
    blk_e,
    npp,
    y,
    w13,
    w2,
    alpha,
    limit,
    bm,
    dn_bn,
    dn_bk,
    dn_cfg,
    base,
    workspace=None,
    compact_sm120=False,
):
    m_max, d = a.shape
    n2, inter = w13.shape[1], w13.shape[1] // 2
    eff_dn_bn = 128 if (d % min(dn_bn, d) != 0 and d % 128 == 0) else min(dn_bn, d)
    # The tile loops floor-divide with no masking on TMA paths: a remainder
    # would leave h or y partly unwritten.
    if n2 % 256 or d % 64 or inter % dn_bk or d % eff_dn_bn:
        raise ValueError(
            f"MAGI-2 grouped GEMMs need 2*inter ({n2}) % 256, head_dim ({d}) % 64, "
            f"inter ({inter}) % {dn_bk} and head_dim % {eff_dn_bn} to be 0"
        )
    dev = a.device
    h = _bf16_scratch(workspace, "hidden", m_max, inter, dev)
    sm120 = (
        base and d == 512 and inter == 2048 and cuda_device_capability(dev) == (12, 0)
    )
    if is_cuda_sm(9, dev) and _gluon_up_ok(a, w13, bm):
        _gluon_up(a, w13.contiguous(), blk_e, npp, h, alpha, limit, bm, base=base)
        if _gluon_dn_ok(h, w2, bm):
            _gluon_dn(h, w2.contiguous(), blk_e, npp, y, bm)
        elif d == 512:
            _down_bf16_ws_kernel[(_NUM_SMS,)](
                h,
                w2,
                blk_e,
                npp,
                y,
                m_max,
                w2.shape[0] * d,
                NUM_SMS=_NUM_SMS,
                K=inter,
                N=d,
                BM=bm,
                BN=eff_dn_bn,
                BK=dn_bk,
                num_warps=8,
                num_stages=3,
            )
        else:
            _down_bf16_kernel[(_NUM_SMS,)](
                h,
                w2,
                blk_e,
                npp,
                y,
                m_max,
                w2.shape[0] * d,
                NUM_SMS=_NUM_SMS,
                K=inter,
                N=d,
                BM=bm,
                BN=eff_dn_bn,
                BK=dn_bk,
                num_warps=dn_cfg[0],
                num_stages=dn_cfg[1],
            )
    elif (
        bm == 256
        and base
        and _HAS_GLUON_SM10X
        and is_cuda_sm(10, dev)
        and d == 512
        and inter == 2048
        and alpha == 1.702
        and limit == 7.0
    ):
        _gluon_sm10x_2cta_bf16(a, blk_e, npp, h, y, w13, w2, alpha, limit)
    elif sm120 or is_cuda_sm(10, dev) or (is_cuda_sm(9, dev) and d == 512):
        # Tuned on B200 at the preview's shapes (4 warps; 4 and 3 stages). Hopper
        # needs 8 warps for 256-wide tiles: 4 run at a sixth of the speed.
        warps = 4 if is_cuda_sm(10, dev) else 8
        base_sm10x = (
            base
            and d == 512
            and inter == 2048
            and alpha == 1.702
            and limit == 7.0
            and is_cuda_sm(10, dev)
        )
        # The smaller tiles help 32 GiB cards with four local GPTQ heads.
        narrow = (
            sm120
            and compact_sm120
            and torch.cuda.get_device_properties(dev).total_memory <= (32 << 30)
        )
        up_grid = 2 * _NUM_SMS if narrow else _NUM_SMS
        up_bk = 32 if sm120 and not narrow else min(64, d)
        up_warps = 4 if narrow else (8 if base else warps)
        _up_swiglu_bf16_ws_kernel[(up_grid,)](
            a,
            w13,
            blk_e,
            npp,
            h,
            m_max,
            w13.shape[0] * n2,
            alpha,
            limit,
            NUM_SMS=up_grid,
            K=d,
            N2=n2,
            BM=bm,
            BN=64 if narrow else 256,
            BK=up_bk,
            WS=not sm120,
            TANH=not base,
            BASE=base,
            FAST_RCP=base_sm10x or is_cuda_sm(9, dev),
            BASE_SM10X=base_sm10x,
            num_warps=up_warps,
            num_stages=2
            if sm120
            else (3 if base_sm10x and cuda_device_capability(dev) == (10, 3) else 4),
        )
        down = _down_bf16_kernel if sm120 else _down_bf16_ws_kernel
        down[(_NUM_SMS,)](
            h,
            w2,
            blk_e,
            npp,
            y,
            m_max,
            w2.shape[0] * d,
            NUM_SMS=_NUM_SMS,
            K=inter,
            N=d,
            BM=bm,
            BN=128 if sm120 else eff_dn_bn,
            BK=up_bk if sm120 else dn_bk,
            num_warps=warps,
            num_stages=2 if sm120 and not narrow else 3,
        )
    else:
        raise ValueError(
            "magi2_moe_bf16_ranked runs on sm90, sm100, SM120 Base or ROCm HIP; "
            "check magi2_moe_ranked_supported first"
        )
    return h


def magi2_moe_bf16_ranked(
    tokens,
    topk_ids,
    ranks,
    counts,
    topk_weights,
    w13,
    w2,
    alpha,
    limit,
    bm=128,
    dn_bn=256,
    dn_bk=64,
    dn_cfg=(8, 3),
    round_gu_bf16=False,
    out=None,
    base_mode=None,
    workspace=None,
    host_counts=None,
    exact_small=True,
    *,
    own_out=None,
    own_rank=-1,
    t_local=0,
    id_offset=0,
    gptq_heads=0,
    prefetched=False,
):
    """Routed experts for ids that ``magi2_route_tokens(..., with_ranks=True)``
    already histogrammed: one scan gives the block offsets and one scatter writes
    each token row to its slots, so no align, sort or gather kernel runs and any
    expert count works. ``tokens`` [T, D] bf16, ``topk_ids`` / ``ranks`` [T, k]
    int32, ``counts`` [E] int32, ``w13`` [E, 2I, D] with gate and up rows
    interleaved, ``w2`` [E, D, I]. Padding rows of the GEMM operands stay
    uninitialized; nothing reads their results.

    Use ``magi2_moe_ranked_supported`` before dispatch. HIP uses a dedicated path.
    Base uses the original router and passes None for both ranks and counts.
    Sort each token's selected experts to reproduce the reference reduction order.

    When ``round_gu_bf16=True`` (used by MAGI-2 Base ``fp32_combine=True`` on
    ROCm/HIP), gate and up projections are rounded to bf16 before the SwiGLU7
    clamp to match ``Magi2MultiHeadExperts._unfused`` within 1-2 ULP.
    """
    if not len(tokens):
        return out if out is not None else torch.empty_like(tokens)
    base = (ranks is None) if base_mode is None else base_mode
    if base:
        if bm != 128 or tokens.size(1) != 512 or w13.size(1) != 4096:
            raise ValueError("MAGI-2 Base requires BM=128, D=512 and I=2048")
    if ranks is None:
        topk_ids, order = topk_ids.int().sort(dim=-1)
        topk_weights = topk_weights.gather(1, order)
        if is_hip():
            ranks, counts = _hip_compute_expert_ranks(
                topk_ids,
                w13.shape[0],
                id_offset=id_offset,
                workspace=workspace,
            )
        else:
            counts = topk_ids.new_zeros(w13.shape[0])
            ranks = torch.empty_like(topk_ids)
            n = topk_ids.numel()
            _expert_ranks_kernel[(triton.cdiv(n, 256),)](
                topk_ids, ranks, counts, n, id_offset, BLOCK=256
            )
    if is_hip():
        return _hip_moe_bf16_ranked(
            tokens,
            topk_ids,
            ranks,
            counts,
            topk_weights,
            w13,
            w2,
            alpha,
            limit,
            round_gu_bf16=round_gu_bf16 or base,
            out=out,
            workspace=workspace,
            own_out=own_out,
            own_rank=own_rank,
            t_local=t_local,
            id_offset=id_offset,
        )
    _init_sms(tokens.device)
    eff_bm = bm
    if (
        base
        and _HAS_GLUON_SM10X
        and is_cuda_sm(10, tokens.device)
        and _NUM_SMS >= 2
        and alpha == 1.702
        and limit == 7.0
        and dn_bn == 256
        and dn_bk == 64
        and len(tokens) * topk_ids.size(1) >= 128 * counts.numel()
    ):
        eff_bm = 256
    a, blk_e, npp, pos = _ranked_permute(
        tokens, topk_ids, ranks, counts, eff_bm, workspace
    )
    # Slice after dispatch, on aligned expert tiles. Splitting the input
    # tokens first changes the cuBLAS reduction order for small experts.
    y = a if base else torch.empty_like(a)  # down can reuse the up input
    chunk = len(a)
    small = []
    if base:
        # Leave room for prefetched experts on memory-constrained SM120 cards.
        streaming = (
            prefetched
            and gptq_heads in (4, 8)
            and cuda_device_capability(a.device) == (12, 0)
        )
        scratch_bytes = (512 << 20) if streaming else (2 << 30)
        chunk = scratch_bytes // (w13.size(1) * eff_bm) * eff_bm
        # On Hopper the grouped down GEMM already matches cuBLAS at every count.
        if exact_small and not is_cuda_sm(9, a.device):
            start = 0
            if host_counts is None:
                host_counts = counts.tolist()
            for expert, count in enumerate(host_counts):
                if 0 < count <= 64:
                    small.append((expert, start, count))
                start += triton.cdiv(count, eff_bm) * eff_bm
    for offset in range(0, len(a), chunk):
        part = slice(offset, offset + chunk)
        size = npp if chunk >= len(a) else (npp - offset).clamp(0, chunk)
        h = _grouped_experts(
            a[part],
            blk_e[offset // eff_bm :],
            size,
            y[part],
            w13,
            w2,
            alpha,
            limit,
            eff_bm,
            dn_bn,
            dn_bk,
            dn_cfg,
            base,
            workspace,
            compact_sm120=gptq_heads == 4,
        )
        # cuBLAS changes the down reduction for small M on Blackwell. Each
        # such expert occupies a single tile, so its original shape is intact.
        for expert, start, count in small:
            if offset <= start < offset + chunk:
                rows = slice(start - offset, start - offset + count)
                y[start : start + count] = torch.nn.functional.linear(
                    h[rows], w2[expert]
                )
        del h
    if out is None:
        out = torch.empty_like(tokens, memory_format=torch.contiguous_format)
    return magi2_moe_combine(y, pos, topk_weights, out, base=base)


def _ranked_permute(
    tokens, topk_ids, ranks, counts, bm, workspace=None, *, w8a8=False, dynamic=False
):
    _init_sms(tokens.device)
    n, d = tokens.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    dev = tokens.device
    m_max = triton.cdiv(n * top_k + num_experts * (bm - 1), bm) * bm
    off = _i32_scratch(workspace, "off", num_experts, dev)
    npp = _i32_scratch(workspace, "npp", 1, dev)
    _align_scan_kernel[(1,)](
        counts,
        off,
        npp,
        num_experts,
        BM=bm,
        BLOCK=triton.next_power_of_2(num_experts),
        num_warps=8,
    )
    if w8a8:
        # FP8 inputs occupy the upper half of the BF16 down-projection buffer.
        # After rows [0, end) are consumed by up GEMM on this stream, down can
        # write 2*end bytes per feature before the next unread input (m_max+end).
        y = _bf16_scratch(workspace, "permuted", m_max, d, dev)
        a = y.view(torch.float8_e4m3fn).view(2, m_max, d)[1]
    else:
        a = _bf16_scratch(workspace, "permuted", m_max, d, dev)
    pos = _i32_scratch(workspace, "pos", n * top_k, dev)
    blk_e = _i32_scratch(workspace, "blk_e", m_max // bm, dev)
    row_scale = _f32_scratch(workspace, "row_scale", m_max, dev) if dynamic else None
    R = 8 if dynamic else 16
    tok_src = tokens if tokens.stride(1) == 1 else tokens.contiguous()
    _scatter_bf16_kernel[(triton.cdiv(n, R),)](
        tok_src,
        topk_ids.contiguous(),
        ranks.contiguous(),
        off,
        a,
        pos,
        blk_e,
        n,
        tok_src.stride(0),
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        TOP_K=top_k,
        BM=bm,
        R=R,
        W8A8=w8a8,
        row_scale=row_scale,
        num_warps=4,
    )
    if w8a8:
        return a, blk_e, npp, pos, y, row_scale
    return a, blk_e, npp, pos


@triton.jit
def _grouped_fp8_expert_mm(
    x,
    w,
    scale,
    blk_e,
    npp,
    out,
    m,
    w_rows,
    SMS: tl.constexpr,
    UP: tl.constexpr,
    SM90: tl.constexpr,
    row_scale,
):
    BM: tl.constexpr = 128
    BN: tl.constexpr = 256
    BK: tl.constexpr = 128
    K: tl.constexpr = 512 if UP else 2048
    N: tl.constexpr = 4096 if UP else 512
    NT: tl.constexpr = N // BN
    tiles = tl.load(npp) // BM * NT
    xd = tl.make_tensor_descriptor(
        x, shape=[m, K], strides=[K, 1], block_shape=[BM, BK]
    )
    wd = tl.make_tensor_descriptor(
        w, shape=[w_rows, K], strides=[K, 1], block_shape=[BN, BK]
    )
    if UP:
        yd = tl.make_tensor_descriptor(
            out, shape=[m, N // 2], strides=[N // 2, 1], block_shape=[BM, BN // 2]
        )
    else:
        yd = tl.make_tensor_descriptor(
            out, shape=[m, N], strides=[N, 1], block_shape=[BM, BN]
        )
    for t in tl.range(tl.program_id(0), tiles, SMS, flatten=True, warp_specialize=True):
        pm = t // NT
        pn = t % NT
        expert = tl.maximum(tl.load(blk_e + pm), 0)
        wi = expert * N + pn * BN
        acc = tl.zeros([BM, BN], tl.float32)
        for j in range(K // BK):
            a = xd.load([pm * BM, j * BK])
            b = wd.load([wi, j * BK]).T
            if SM90:
                acc = tl.dot(a, b, acc)
            else:
                acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)
        sc = tl.load(scale + wi + tl.arange(0, BN))
        if UP and SM90:
            # Preserve the original sigmoid during the first three denoising steps.
            sa = tl.load(row_scale + pm * BM + tl.arange(0, BM))
            g, u = tl.split(
                tl.reshape(acc * (sa[:, None] * sc[None, :]), (BM, BN // 2, 2))
            )
            g = tl.minimum(g, 7.0)
            u = tl.minimum(tl.maximum(u, -7.0), 7.0)
            h = g * _sigmoid(1.702, g, True) * (u + 1.0)
            yd.store([pm * BM, pn * (BN // 2)], (h * 8.0).to(out.dtype.element_ty))
        elif UP:
            gate, up = tl.split(
                tl.reshape(acc * (sc[None, :] * (1.0 / 16.0)), (BM, BN // 2, 2))
            )
            gate = tl.minimum(gate, 7.0)
            up = tl.maximum(-7.0, tl.minimum(7.0, up))
            # SwiGLU7 is bounded by 7 * (7 + 1), so x8 fits E4M3.
            # This opt-in E4M3 path tolerates rounding changes at FP8 bin edges:
            # one MUFU op (tanh.approx) folds the x8 scale into 4 * tanh + 4 = 8 * sigmoid.
            th = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=r,r",
                [gate * (1.702 * 0.5)],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            h = (gate * tl.math.fma(4.0, th, 4.0)) * (up + 1.0)
            yd.store([pm * BM, pn * (BN // 2)], h.to(out.dtype.element_ty))
        else:
            yd.store(
                [pm * BM, pn * BN],
                (acc * (sc[None, :] * (1.0 / 8.0))).to(out.dtype.element_ty),
            )


def magi2_moe_sm103_fp8_ranked(
    tokens,
    topk_ids,
    ranks,
    counts,
    topk_weights,
    w13_q,
    w13_s,
    w2_q,
    w2_s,
    *,
    out,
    sm90=False,
    tanh=False,
    workspace=None,
):
    """One Base head with ranked local ids and FP8 per-row expert weights.

    SM103 uses a static input scale of 16. SM90 uses per-token scaling and
    optionally approximates the SwiGLU sigmoid with tanh. Both keep FP32
    routing weights and accumulation, with BF16 down output before combine.
    """
    if not len(tokens):
        return out
    if not (
        tokens.shape == out.shape == (len(tokens), 512)
        and out.stride(1) == 1
        and topk_ids.shape == ranks.shape == topk_weights.shape == (len(tokens), 8)
        and w13_q.shape == (counts.numel(), 4096, 512)
        and w2_q.shape == (counts.numel(), 512, 2048)
        and w13_s.shape == w13_q.shape[:2]
        and w2_s.shape == w2_q.shape[:2]
        and w13_q.dtype == w2_q.dtype == torch.float8_e4m3fn
        and all(t.is_contiguous() for t in (w13_q, w13_s, w2_q, w2_s, counts))
    ):
        raise ValueError("Invalid MAGI-2 Base W8A8 head layout")
    if sm90:
        from .magi2_moe_hopper import up as hopper_up

    _init_sms(tokens.device)
    use_2cta = (
        not sm90
        and _HAS_GLUON_SM10X
        and is_cuda_sm(10, tokens.device)
        and _NUM_SMS >= 2
        and len(tokens) * 8 >= 1280 * counts.numel()
    )
    bm = 256 if use_2cta else 128
    a, blk_e, npp, pos, y, sa = _ranked_permute(
        tokens, topk_ids, ranks, counts, bm, workspace, w8a8=True, dynamic=sm90
    )
    chunk = 1 << (19 if sm90 else 20)  # Bound the intermediate to 1 or 2 GiB.
    h = a.new_empty((min(chunk, len(a)), 2048))
    for offset in range(0, len(a), chunk):
        part = slice(offset, offset + chunk)
        size = npp if chunk >= len(a) else (npp - offset).clamp(0, chunk)
        blocks = blk_e[offset // bm :]
        if use_2cta:
            _gluon_sm10x_2cta_fp8(
                a[part],
                blocks,
                size,
                h[: len(a[part])],
                y[part],
                w13_q,
                w13_s,
                w2_q,
                w2_s,
            )
            continue
        for up, x, w, scale, dst in (
            (True, a[part], w13_q, w13_s, h),
            (False, h, w2_q, w2_s, y[part]),
        ):
            if sm90 and up and tanh:
                hopper_up(x, sa[part], w, scale, blocks, size, dst, _NUM_SMS)
                continue
            _grouped_fp8_expert_mm[(_NUM_SMS,)](
                x,
                w,
                scale,
                blocks,
                size,
                dst,
                len(a[part]),
                scale.numel(),
                _NUM_SMS,
                up,
                SM90=sm90,
                row_scale=sa[part] if sm90 and up else None,
                num_stages=4
                if (
                    up and not sm90 and cuda_device_capability(tokens.device) == (10, 0)
                )
                else 3,
                num_warps=8,
            )
    _combine_kernel[(len(tokens),)](
        y,
        pos,
        topk_weights.float().contiguous(),
        out,
        out.stride(0),
        D=512,
        BLOCK_D=512,
        TOP_K=8,
        enable_fp_fusion=sm90,
        num_warps=4 if sm90 else 1,
    )
    return out


# --------------------------------------------------------------------------- #
# ROCm / HIP (CDNA4 / gfx950) exact-offset XCD-swizzled MoE kernels:
# M-tile parallel BF16 and FP8, plus MXFP8 activation packing for A8W4.
#
# Key design choices tuned on MI355X (gfx950, 8 XCDs, 256 CUs):
# 1. Exact offsets (no BM-block padding): eliminates 1.2x-4.0x wasted compute
#    at small/medium token counts and avoids duplicating [N, D] tokens x top_k.
# 2. Zero-CPU-sync GPU M-tile block-table dispatch (BF16 UP & DN): partitions
#    every expert's M range into independent BM tiles so 28x-512x hot-expert
#    skew spreads across all 256 CUs without host sync or tail stragglers.
# 3. 8-XCD PID remap + GROUP_M tile swizzle + column-major B loads without
#    tl.trans + unmasked K-loop (clamped tail rows): maximizes L2 reuse and
#    MFMA utilization (>820 TF/s UP, >1050 TF/s DN on 10s real skew).
# 4. Dual accumulators (ag, au) for gate and up: removes tl.split/tl.reshape
#    register shuffles in the SwiGLU7 epilogue.
# 5. Fast exp2-based sigmoid: matches BF16 SwiGLU7 within 1 ULP while cutting
#    UP epilogue cost by ~15-19%.
# 6. 64-bit scalar base pointers + 64-bit output row scatter: zero int32
#    overflow even on 10s-30s 480B video (M_slots > 3.6M) and EP=1 (4096 exp).
# --------------------------------------------------------------------------- #
FP8_MAX = 448.0
_AMAX_FLOOR = 1e-12


@triton.jit
def _hip_xcd_remap(pid, num_pids, NUM_XCD: tl.constexpr = 8):
    if num_pids >= NUM_XCD:
        q = num_pids // NUM_XCD
        r = num_pids % NUM_XCD
        xcd = pid % NUM_XCD
        local_id = pid // NUM_XCD
        if local_id < q:
            return xcd * q + tl.minimum(xcd, r) + local_id
        else:
            return xcd * q + xcd + local_id
    return pid


@triton.jit
def _hip_swiglu7_f32_fast(g, u, neg_alpha_log2e, g_floor, limit):
    # Clamp g >= g_floor (-95 / alpha, e.g. -55.8 for alpha=1.702) so g stays
    # finite even for -inf inputs while exp2(neg_alpha_log2e * g_floor) = +inf
    # -> v_rcp_f32(+inf) = 0.0 -> finite g * 0.0 = -0.0 with zero NaNs and zero
    # branch/where overhead. On CDNA4, v_rcp_f32 matches IEEE 1/den in BF16.
    g = tl.maximum(tl.minimum(g, limit), g_floor)
    u = tl.maximum(tl.minimum(u, limit), -limit)
    den = 1.0 + tl.math.exp2(neg_alpha_log2e * g)
    inv = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return g * inv * (u + 1.0)


@triton.jit
def _hip_swiglu7_bf16(g, u, neg_alpha_log2e, g_floor, limit):
    return _hip_swiglu7_f32_fast(g, u, neg_alpha_log2e, g_floor, limit).to(tl.bfloat16)


@triton.jit
def _hip_slot_order_kernel(
    ids_ptr,
    rank_ptr,
    off_ptr,
    order_ptr,
    n_slots,
    id_stride_t,
    rk_stride_t,
    id_offset,
    TOP_K: tl.constexpr,
    CONTIG_IDS: tl.constexpr,
    R: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    m = s < n_slots
    if CONTIG_IDS:
        e = tl.load(ids_ptr + s, mask=m, other=id_offset) - id_offset
        rk = tl.load(rank_ptr + s, mask=m, other=0)
    else:
        tok = s // TOP_K
        kk = s % TOP_K
        e = (
            tl.load(ids_ptr + tok * id_stride_t + kk, mask=m, other=id_offset)
            - id_offset
        )
        rk = tl.load(rank_ptr + tok * rk_stride_t + kk, mask=m, other=0)
    dest = tl.load(off_ptr + e, mask=m, other=0) + rk
    tl.store(order_ptr + dest.to(tl.int64), s.to(tl.int32), mask=m)


@triton.jit
def _hip_exact_scan_mtiles_kernel(
    cnt_ptr,
    off_ptr,
    up_toff_ptr,
    dn_toff_ptr,
    E,
    UP_BM: tl.constexpr,
    DN_BM: tl.constexpr,
    SAME_BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.arange(0, BLOCK)
    m = e < E
    c = tl.load(cnt_ptr + e, mask=m, other=0)
    incl_c = tl.cumsum(c, 0)
    tl.store(off_ptr + e, incl_c - c, mask=m)
    up_nt = (c + UP_BM - 1) // UP_BM
    up_incl = tl.cumsum(up_nt, 0)
    tl.store(up_toff_ptr + e, up_incl - up_nt, mask=m)
    tl.store(up_toff_ptr + E, tl.sum(up_nt, 0))
    if not SAME_BM:
        dn_nt = (c + DN_BM - 1) // DN_BM
        dn_incl = tl.cumsum(dn_nt, 0)
        tl.store(dn_toff_ptr + e, dn_incl - dn_nt, mask=m)
        tl.store(dn_toff_ptr + E, tl.sum(dn_nt, 0))


@triton.jit
def _hip_fill_mtiles_kernel(
    cnt_ptr,
    up_toff_ptr,
    up_te_ptr,
    up_tm0_ptr,
    dn_toff_ptr,
    dn_te_ptr,
    dn_tm0_ptr,
    UP_BM: tl.constexpr,
    DN_BM: tl.constexpr,
    SAME_BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    cnt = tl.load(cnt_ptr + e)
    if cnt == 0:
        return
    t0 = tl.load(up_toff_ptr + e)
    nt = (cnt + UP_BM - 1) // UP_BM
    for base in range(0, nt, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        m = idx < nt
        tl.store(up_te_ptr + t0 + idx, e, mask=m)
        tl.store(up_tm0_ptr + t0 + idx, idx * UP_BM, mask=m)
    if not SAME_BM:
        dt0 = tl.load(dn_toff_ptr + e)
        dnt = (cnt + DN_BM - 1) // DN_BM
        for base in range(0, dnt, BLOCK):
            idx = base + tl.arange(0, BLOCK)
            m = idx < dnt
            tl.store(dn_te_ptr + dt0 + idx, e, mask=m)
            tl.store(dn_tm0_ptr + dt0 + idx, idx * DN_BM, mask=m)


@triton.jit(do_not_specialize=["own_start", "own_len"])
def _hip_combine_direct_kernel(
    y_ptr,
    w_ptr,
    out_ptr,
    own_out_ptr,
    w_stride_t,
    out_stride_t,
    own_stride_t,
    own_start,
    own_len,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TOP_K: tl.constexpr,
    SPLIT_OWN: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_slot = row * TOP_K
    w_base = row * w_stride_t
    for k in tl.static_range(TOP_K):
        w = tl.load(w_ptr + w_base + k)
        y = tl.load(y_ptr + (base_slot + k) * D + d, mask=dm, other=0.0).to(tl.float32)
        acc += w * y
    val = acc.to(out_ptr.dtype.element_ty)
    if SPLIT_OWN:
        own_lo = own_start.to(tl.int64)
        if row >= own_lo and row < own_lo + own_len.to(tl.int64):
            tl.store(
                own_out_ptr + (row - own_lo) * own_stride_t + d,
                val,
                mask=dm,
            )
        else:
            tl.store(out_ptr + row * out_stride_t + d, val, mask=dm)
    else:
        tl.store(out_ptr + row * out_stride_t + d, val, mask=dm)


def _empty_moe_output(tokens, out, own_out):
    n, d = tokens.shape
    if own_out is not None and n > 0:
        own_out.zero_()
    if out is None:
        return torch.zeros((n, d), dtype=tokens.dtype, device=tokens.device)
    if n > 0:
        out.zero_()
    return out


def _check_chunk_aliasing(op_name, tokens, out, own_out, own_lo, own_hi):
    for name, buf, start, end in (
        ("out", out, 0, len(tokens)),
        ("own_out", own_out, own_lo, own_hi),
    ):
        if buf is not None and _tensors_may_overlap(tokens, buf):
            if (
                buf.data_ptr() != tokens[start:end].data_ptr()
                or buf.stride() != tokens.stride()
                or buf.dtype != tokens.dtype
            ):
                raise ValueError(
                    f"{op_name}: chunked execution does not support shifted "
                    f"storage overlap between tokens and {name}"
                )


def _chunk_owned_rows(own_out, own_lo, own_hi, lo, hi):
    """Return the local output slice and its offset relative to this token chunk."""
    a, b = max(own_lo, lo), min(own_hi, hi)
    if a >= b:
        return None, None
    return own_out[a - own_lo : b - own_lo], a - lo


def _owned_rows(tokens, n, d, own_out, own_rank, t_local, own_start):
    """Validate either rank-based ownership or a partial range within a chunk."""
    if own_start is not None and (own_rank >= 0 or t_local > 0):
        raise ValueError("Pass either own_start or (own_rank, t_local), not both")
    if own_out is None:
        return 0, 0
    if own_out.ndim != 2:
        raise ValueError(f"Expected 2D own_out, got {tuple(own_out.shape)}")
    if own_start is None:
        own_start = own_rank * t_local
    else:
        t_local = own_out.shape[0]
    end = own_start + t_local
    if (
        own_start < 0
        or t_local <= 0
        or end > n
        or own_out.shape != (t_local, d)
        or own_out.dtype != tokens.dtype
        or own_out.device != tokens.device
        or own_out.stride(1) != 1
    ):
        raise ValueError(
            f"Invalid own_out slice [{own_start}, {end}) for ({n}, {d}) {tokens.dtype} "
            f"on {tokens.device}: got {tuple(own_out.shape)} {own_out.dtype} "
            f"on {own_out.device} stride={own_out.stride()}"
        )
    return own_start, end


def _validate_moe_out_buffers(
    tokens: torch.Tensor,
    n: int,
    d: int,
    out: torch.Tensor | None,
    own_out: torch.Tensor | None,
    own_rank: int,
    t_local: int,
    own_start: int | None = None,
) -> tuple[int, int]:
    if out is not None:
        if (
            out.ndim != 2
            or out.shape != (n, d)
            or out.dtype != tokens.dtype
            or out.device != tokens.device
            or out.stride(1) != 1
        ):
            raise ValueError(
                f"MAGI-2 combine out must be ({n}, {d}) {tokens.dtype} on "
                f"{tokens.device} with stride(1)==1, got {tuple(out.shape)} "
                f"{out.dtype} on {out.device} stride={out.stride()}"
            )
    return _owned_rows(tokens, n, d, own_out, own_rank, t_local, own_start)


def _hip_launch_combine(
    y: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    *,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    own_start: int | None = None,
) -> None:
    n, d = out.shape
    top_k = topk_weights.shape[1]
    if topk_weights.shape[0] != n or y.shape != (n * top_k, d):
        raise ValueError(
            f"Combine shape mismatch: y={tuple(y.shape)}, "
            f"weights={tuple(topk_weights.shape)}, out={tuple(out.shape)}"
        )
    if out.stride(1) != 1:
        raise ValueError("MAGI-2 combine output must be contiguous along the last dim")
    split_own = own_out is not None
    eff_own_start, own_end = _owned_rows(
        out, n, d, own_out, own_rank, t_local, own_start
    )
    eff_own_len = own_end - eff_own_start
    if topk_weights.dtype == torch.float32 and topk_weights.stride(1) == 1:
        w_src = topk_weights
    else:
        w_src = topk_weights.float().contiguous()
    _hip_combine_direct_kernel[(n,)](
        y,
        w_src,
        out,
        own_out if split_own else out,
        w_src.stride(0),
        out.stride(0),
        own_out.stride(0) if split_own else out.stride(0),
        eff_own_start,
        eff_own_len,
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        TOP_K=top_k,
        SPLIT_OWN=split_own,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "t_local",
        "x_stride_t",
        "ep_rank",
        "head_idx",
    ]
)
def _hip_pack_gather_head_sdma_kernel(
    x_ptr,
    send_ptr,
    own_recv_ptr,
    t_local,
    x_stride_t,
    ep_rank,
    head_idx,
    EP_SIZE: tl.constexpr,
    H_LOC: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    ALIGNED: tl.constexpr,
    ST_WT: tl.constexpr,
):
    """Pack one local head ``head_idx`` (or full shard when ``H_LOC == 1``) from
    ``x [T_local, ep * H_LOC * WIDTH]`` into ``send_ptr [ep, T_local, WIDTH]``
    (peers) and ``own_recv_ptr [T_local, WIDTH]`` (local rank) in a single pass."""
    pid = tl.program_id(0)
    NW: tl.constexpr = (WIDTH + BLOCK_W - 1) // BLOCK_W
    TILES_PER_ROW: tl.constexpr = EP_SIZE * NW
    t = (pid // TILES_PER_ROW).to(tl.int64)
    rem = pid % TILES_PER_ROW
    p = rem // NW
    wi = rem % NW
    p64 = p.to(tl.int64)
    t_local64 = t_local.to(tl.int64)
    x_stride64 = x_stride_t.to(tl.int64)
    w = wi * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < WIDTH
    is_own = p == ep_rank

    col_idx = p64 if H_LOC == 1 else (p64 * H_LOC + head_idx.to(tl.int64))
    x_base = x_ptr + t * x_stride64 + col_idx * WIDTH
    if ALIGNED:
        vals = tl.load(x_base + w)
    else:
        vals = tl.load(x_base + w, mask=w_mask)
    # Keep own_recv_ptr and send_ptr stores in separate branches so scf.if
    # never yields a pointer with mixed tt.pointer_range attributes (>4 GiB
    # SDMA ring vs small send scratch on ROCm Triton).
    if is_own:
        own_base = own_recv_ptr + t * WIDTH
        if ALIGNED:
            if ST_WT:
                tl.store(own_base + w, vals, cache_modifier=".wt")
            else:
                tl.store(own_base + w, vals)
        else:
            tl.store(own_base + w, vals, mask=w_mask)
    else:
        send_base = send_ptr + (p64 * t_local64 + t) * WIDTH
        if ALIGNED:
            if ST_WT:
                tl.store(send_base + w, vals, cache_modifier=".wt")
            else:
                tl.store(send_base + w, vals)
        else:
            tl.store(send_base + w, vals, mask=w_mask)


def magi2_moe_pack_gather_sdma(
    x: torch.Tensor,
    send_dst: torch.Tensor,
    own_recv_dst: torch.Tensor,
    ep_size: int,
    ep_rank: int,
) -> None:
    """Fused pack for MoE gather SDMA: writes peers into ``send_dst`` and this
    rank's own shard directly into ``own_recv_dst`` in a single pass."""
    if x.shape[0]:
        magi2_moe_pack_gather_head_sdma(
            x, send_dst, own_recv_dst, ep_size, ep_rank, 0, 1
        )


def magi2_moe_pack_gather_head_sdma(
    x: torch.Tensor,
    send_dst: torch.Tensor,
    own_recv_dst: torch.Tensor,
    ep_size: int,
    ep_rank: int,
    head_idx: int,
    h_loc: int,
) -> None:
    """Fused single-head pack for bidirectional H-head gather SDMA."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T_local, hidden], got {tuple(x.shape)}")
    t_local, hidden = x.shape
    if ep_size <= 0 or h_loc <= 0:
        raise ValueError(f"ep_size ({ep_size}) and h_loc ({h_loc}) must be positive")
    if not (0 <= ep_rank < ep_size):
        raise ValueError(f"ep_rank ({ep_rank}) out of range [0, {ep_size})")
    if not (0 <= head_idx < h_loc):
        raise ValueError(f"head_idx ({head_idx}) out of range [0, {h_loc})")
    if hidden % (ep_size * h_loc) != 0:
        raise ValueError(
            f"hidden ({hidden}) must be divisible by ep_size * h_loc ({ep_size * h_loc})"
        )
    width = hidden // (ep_size * h_loc)
    if (
        not send_dst.is_contiguous()
        or not own_recv_dst.is_contiguous()
        or send_dst.dtype != x.dtype
        or own_recv_dst.dtype != x.dtype
        or send_dst.device != x.device
        or own_recv_dst.device != x.device
    ):
        raise ValueError(
            "send_dst and own_recv_dst must be contiguous with matching dtype and device"
        )
    if send_dst.numel() < ep_size * t_local * width:
        raise ValueError(
            f"send_dst numel ({send_dst.numel()}) < ep_size * t_local * width ({ep_size * t_local * width})"
        )
    if own_recv_dst.numel() < t_local * width:
        raise ValueError(
            f"own_recv_dst numel ({own_recv_dst.numel()}) < t_local * width ({t_local * width})"
        )
    if t_local == 0:
        return
    x_src = x if x.stride(1) == 1 else x.contiguous()
    esz = x_src.element_size()
    vec = 8 // esz if (esz < 8 and 8 % esz == 0) else 1
    use_i64 = (
        vec > 1
        and width % vec == 0
        and x_src.stride(0) % vec == 0
        and x_src.data_ptr() % 8 == 0
        and x_src.storage_offset() % vec == 0
        and send_dst.data_ptr() % 8 == 0
        and send_dst.storage_offset() % vec == 0
        and own_recv_dst.data_ptr() % 8 == 0
        and own_recv_dst.storage_offset() % vec == 0
    )
    if use_i64:
        x_v = x_src.view(torch.int64)
        send_v = send_dst.reshape(-1).view(torch.int64)
        own_v = own_recv_dst.reshape(-1).view(torch.int64)
        w_eff = width // vec
        stride_eff = x_v.stride(0)
        block_w = min(triton.next_power_of_2(w_eff), 256)
        nw = max(1, block_w // 128)
        st_wt = is_hip()
    else:
        x_v = x_src
        send_v = send_dst
        own_v = own_recv_dst
        w_eff = width
        stride_eff = x_src.stride(0)
        block_w = min(triton.next_power_of_2(w_eff), 1024)
        nw = max(1, min(4, block_w // 256))
        st_wt = False
    n_w = triton.cdiv(w_eff, block_w)
    _hip_pack_gather_head_sdma_kernel[(t_local * ep_size * n_w,)](
        x_v,
        send_v,
        own_v,
        t_local,
        stride_eff,
        ep_rank,
        head_idx,
        EP_SIZE=ep_size,
        H_LOC=h_loc,
        WIDTH=w_eff,
        BLOCK_W=block_w,
        ALIGNED=(w_eff % block_w == 0),
        ST_WT=st_wt,
        num_warps=nw,
    )


@triton.jit
def _hip_route_base_fast_kernel(
    tok_ptr,
    gate3_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    T,
    route_scale,
    norm_eps,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    GSTRIDE: tl.constexpr,
):
    """High-throughput ROCm/HIP Base router with BT=64 MFMA tiling (exact 3-term)."""
    T64 = T.to(tl.int64)
    n_tiles = tl.cdiv(T64, BT)
    pid = tl.program_id(0).to(tl.int64)
    h = pid // n_tiles
    tile = pid % n_tiles
    t0 = tile * BT
    dt = tl.arange(0, BT)
    tm = (t0 + dt) < T64
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)

    tok_base = tok_ptr + (t0 * H + h) * D
    g_base = gate3_ptr + h * (E * D)
    acc = tl.zeros((BT, E), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_base + dt[:, None] * (H * D) + (d0 + dd[None, :]),
            mask=tm[:, None],
            other=0.0,
        )
        off = e[None, :] * D + (d0 + dd[:, None])
        acc = tl.dot(x, tl.load(g_base + 2 * GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(g_base + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(g_base + off), acc)

    one = tl.full((BT, E), 1.0, tl.float32)
    score = tl.div_rn(one, one + _extra_libdevice.exp(-acc))

    bias = tl.load(bias_ptr + h * E + e)
    biased = score + bias[None, :]

    kk = tl.arange(0, TOP_K)
    sel_ids = tl.zeros((BT, TOP_K), dtype=tl.int32)
    sel_w = tl.zeros((BT, TOP_K), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)

    if NORM:
        w_abs = tl.abs(sel_w)
        ev, od = tl.split(tl.reshape(w_abs, (BT, 4, 2)))
        p0, p1 = tl.split(tl.reshape(ev + od, (BT, 2, 2)))
        q0, q1 = tl.split(p0 + p1)
        total = q0 + q1
        sel_w = tl.div_rn(sel_w, tl.maximum(total, norm_eps)[:, None]) * route_scale
    else:
        sel_w = sel_w * route_scale

    sel_ids_safe = tl.minimum(sel_ids, E - 1)
    pair = (sel_ids_safe.to(tl.uint64) << 32) | sel_w.to(tl.uint32, bitcast=True).to(
        tl.uint64
    )
    sp = tl.sort(pair, dim=1)
    out_ids = (sp >> 32).to(tl.int32)
    out_w = (sp & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    out_off = (h * T64 + t0 + dt[:, None]) * TOP_K + kk[None, :]
    tl.store(ids_ptr + out_off, out_ids, mask=tm[:, None])
    tl.store(w_ptr + out_off, out_w, mask=tm[:, None])


def magi2_route_base_fast_hip(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
    *,
    terms: int = 3,
    fast_sig: bool = False,
    workspace: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Exact three-term ROCm/HIP Base router with reusable scratch buffers."""
    if terms != 3 or fast_sig:
        raise ValueError(
            "magi2_route_base_fast_hip only supports terms=3, fast_sig=False"
        )
    if not (
        tokens.is_cuda
        and is_hip()
        and tokens.dtype == torch.bfloat16
        and tokens.ndim == 3
        and top_k == 8
    ):
        return None
    num_tokens, heads, dim = tokens.shape
    if gate3.ndim != 3 or gate3.shape[0] != 3 or gate3.dtype != torch.bfloat16:
        return None
    if gate3.shape[1] % heads != 0 or gate3.shape[2] != dim:
        return None
    experts = gate3.shape[1] // heads
    if dim % 64 != 0 or experts < 16 or experts > 256 or (experts & (experts - 1)):
        return None

    from sglang.kernels.ops.diffusion.routing.magi2_route_triton import (
        _launch_head_expert_ranks_hip,
    )

    tokens = tokens.contiguous()
    gate3 = gate3.contiguous()
    expert_bias = expert_bias.float().contiguous()
    dev = tokens.device
    ids = _hip_scratch(
        workspace, "hip_route_ids", (heads, num_tokens, top_k), torch.int32, dev
    )
    weights = _hip_scratch(
        workspace, "hip_route_w", (heads, num_tokens, top_k), torch.float32, dev
    )
    ranks = _hip_scratch(
        workspace, "hip_route_ranks", (heads, num_tokens, top_k), torch.int32, dev
    )
    counts = _hip_scratch(
        workspace, "hip_route_counts", (heads, experts), torch.int32, dev
    )
    counts.zero_()
    if num_tokens == 0:
        return ids, weights, ranks, counts

    bt = 64
    _hip_route_base_fast_kernel[(heads * triton.cdiv(num_tokens, bt),)](
        tokens,
        gate3,
        expert_bias,
        ids,
        weights,
        num_tokens,
        route_scale,
        norm_eps,
        H=heads,
        D=dim,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BT=bt,
        BD=64,
        GSTRIDE=gate3[0].numel(),
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        waves_per_eu=2,
        enable_fp_fusion=False,
    )
    _launch_head_expert_ranks_hip(
        ids, ranks, counts, heads, num_tokens * top_k, experts
    )
    return ids, weights, ranks, counts


@triton.jit(do_not_specialize=["t_local", "head_slot_elems"])
def _hip_unpack_scatter_hm_kernel(
    recv_ptr,
    out_ptr,
    t_local,
    head_slot_elems,
    EP_SIZE: tl.constexpr,
    H_LOC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALIGNED: tl.constexpr = True,
    ST_WT: tl.constexpr = False,
):
    """Unpack head-major ``recv [H_loc, ep, T_local, D]`` (with ``head_slot_elems``
    stride between heads) straight into token-major ``out [T_local, ep * H_loc * D]``.

    Uses a 1D ``(peer, head)``-innermost grid with scalar 64-bit base pointers
    and 32-bit intra-row offsets so aligned calls reinterpret BF16 as int64
    (16B dwordx4 loads/stores at >6 TB/s on MI355X).
    """
    pid = tl.program_id(0)
    N_PH: tl.constexpr = EP_SIZE * H_LOC
    ND: tl.constexpr = (D + BLOCK_D - 1) // BLOCK_D
    TILES_PER_ROW: tl.constexpr = N_PH * ND
    t = (pid // TILES_PER_ROW).to(tl.int64)
    rem = pid % TILES_PER_ROW
    ph = rem // ND
    di = rem % ND
    p = (ph // H_LOC).to(tl.int64)
    h = (ph % H_LOC).to(tl.int64)
    t_local64 = t_local.to(tl.int64)
    slot64 = head_slot_elems.to(tl.int64)
    d = di * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < D

    src_base = recv_ptr + h * slot64 + (p * t_local64 + t) * D
    dst_base = out_ptr + t * (N_PH * D) + ph.to(tl.int64) * D
    if ALIGNED:
        vals = tl.load(src_base + d)
        if ST_WT:
            tl.store(dst_base + d, vals, cache_modifier=".wt")
        else:
            tl.store(dst_base + d, vals)
    else:
        vals = tl.load(src_base + d, mask=d_mask)
        tl.store(dst_base + d, vals, mask=d_mask)


def magi2_moe_unpack_scatter_head_major(
    recv_hm: torch.Tensor,
    out: torch.Tensor,
    ep_size: int,
    local_num_heads: int,
    head_dim: int,
    head_slot_elems: int,
) -> None:
    """Single-pass unpack from head-major SDMA receive slot into token-major ``out``."""
    t_local = out.shape[0]
    if t_local == 0:
        return
    esz = out.element_size()
    vec = 8 // esz if (esz < 8 and 8 % esz == 0) else 1
    use_i64 = (
        vec > 1
        and head_dim % vec == 0
        and head_slot_elems % vec == 0
        and recv_hm.is_contiguous()
        and recv_hm.numel() % vec == 0
        and recv_hm.data_ptr() % 8 == 0
        and recv_hm.storage_offset() % vec == 0
        and out.is_contiguous()
        and out.numel() % vec == 0
        and out.data_ptr() % 8 == 0
        and out.storage_offset() % vec == 0
    )
    if use_i64:
        recv_v = recv_hm.reshape(-1).view(torch.int64)
        out_v = out.reshape(-1).view(torch.int64)
        d_eff = head_dim // vec
        slot_eff = head_slot_elems // vec
        block_d = min(triton.next_power_of_2(d_eff), 128)
        nw = 1
        st_wt = is_hip()
    else:
        recv_v = recv_hm
        out_v = out
        d_eff = head_dim
        slot_eff = head_slot_elems
        block_d = min(triton.next_power_of_2(d_eff), 512)
        nw = max(1, min(4, block_d // 256))
        st_wt = False
    n_d = triton.cdiv(d_eff, block_d)
    _hip_unpack_scatter_hm_kernel[(t_local * ep_size * local_num_heads * n_d,)](
        recv_v,
        out_v,
        t_local,
        slot_eff,
        EP_SIZE=ep_size,
        H_LOC=local_num_heads,
        D=d_eff,
        BLOCK_D=block_d,
        ALIGNED=(d_eff % block_d == 0),
        ST_WT=st_wt,
        num_warps=nw,
    )


@triton.jit(do_not_specialize=["t_local", "head_slot_elems"])
def _hip_unpack_scatter_hm_fp8_1pass_kernel(
    recv_ptr,
    out_q_ptr,
    out_s_ptr,
    t_local,
    head_slot_elems,
    FP8_MAX: tl.constexpr,
    EP_SIZE: tl.constexpr,
    H_LOC: tl.constexpr,
    D: tl.constexpr,
    N_PH_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """Single-pass fused head-major SDMA scatter unpack + per-token FP8 e4m3fn quant.

    One CTA owns one token row ``[EP_SIZE * H_LOC, D]`` completely in registers,
    avoiding the full ``[T_local, mid]`` BF16 intermediate write + read (2.33x
    less HBM traffic, ~931 MB peak VRAM saved at 10s).
    """
    t = tl.program_id(0).to(tl.int64)
    t_local64 = t_local.to(tl.int64)
    slot64 = head_slot_elems.to(tl.int64)
    N_PH: tl.constexpr = EP_SIZE * H_LOC

    ph = tl.arange(0, N_PH_PAD)
    d = tl.arange(0, D_PAD)
    if ALIGNED:
        p = (ph // H_LOC).to(tl.int64)
        h = (ph % H_LOC).to(tl.int64)
        src_ptrs = (
            recv_ptr
            + h[:, None] * slot64
            + (p[:, None] * t_local64 + t) * D
            + d[None, :]
        )
        x = tl.load(src_ptrs).to(tl.float32)
    else:
        ph_mask = ph < N_PH
        d_mask = d < D
        mask = ph_mask[:, None] & d_mask[None, :]
        ph_safe = tl.where(ph_mask, ph, 0)
        p = (ph_safe // H_LOC).to(tl.int64)
        h = (ph_safe % H_LOC).to(tl.int64)
        src_ptrs = (
            recv_ptr
            + h[:, None] * slot64
            + (p[:, None] * t_local64 + t) * D
            + d[None, :]
        )
        x = tl.load(src_ptrs, mask=mask, other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(x))
    scale = tl.maximum(amax, 1e-12) / FP8_MAX
    inv_scale = 1.0 / scale
    q = tl.minimum(tl.maximum(x * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )

    dst_ptrs = out_q_ptr + t * (N_PH * D) + ph[:, None].to(tl.int64) * D + d[None, :]
    if ALIGNED:
        tl.store(dst_ptrs, q)
    else:
        tl.store(dst_ptrs, q, mask=mask)
    tl.store(out_s_ptr + t, scale)


def magi2_moe_unpack_scatter_head_major_fp8(
    recv_hm: torch.Tensor,
    ep_size: int,
    local_num_heads: int,
    head_dim: int,
    head_slot_elems: int,
    t_local: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass head-major SDMA scatter unpack + per-token rowwise FP8 quant.

    Returns ``(out_q, out_s)`` with ``out_q [t_local, ep_size * local_num_heads * head_dim]``
    in ``float8_e4m3fn`` and ``out_s [t_local, 1]`` in ``float32``.
    """
    n_ph = ep_size * local_num_heads
    hidden = n_ph * head_dim
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    out_q = torch.empty((t_local, hidden), dtype=fp8_dtype, device=recv_hm.device)
    out_s = torch.empty((t_local, 1), dtype=torch.float32, device=recv_hm.device)
    if t_local == 0 or hidden == 0:
        return out_q, out_s

    recv_c = recv_hm if recv_hm.is_contiguous() else recv_hm.contiguous()
    n_ph_pad = triton.next_power_of_2(n_ph)
    d_pad = triton.next_power_of_2(head_dim)
    total_pad = n_ph_pad * d_pad
    if total_pad <= 16384:
        nw = 8 if total_pad >= 4096 else (4 if total_pad >= 1024 else 2)
        _hip_unpack_scatter_hm_fp8_1pass_kernel[(t_local,)](
            recv_c,
            out_q,
            out_s,
            t_local,
            head_slot_elems,
            FP8_MAX=fp8_max,
            EP_SIZE=ep_size,
            H_LOC=local_num_heads,
            D=head_dim,
            N_PH_PAD=n_ph_pad,
            D_PAD=d_pad,
            ALIGNED=(n_ph == n_ph_pad and head_dim == d_pad),
            num_warps=nw,
        )
        return out_q, out_s

    tmp = torch.empty((t_local, hidden), dtype=recv_c.dtype, device=recv_c.device)
    magi2_moe_unpack_scatter_head_major(
        recv_c, tmp, ep_size, local_num_heads, head_dim, head_slot_elems
    )
    x_f = tmp.float()
    out_s = (
        x_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / fp8_max
    ).contiguous()
    out_q = (x_f / out_s).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
    return out_q, out_s


@triton.jit(do_not_specialize=["n_tokens", "id_offset", "tok_per_blk"])
def _hip_expert_ranks_pass1_kernel(
    ids_ptr,
    ranks_ptr,
    bhist_ptr,
    n_tokens,
    id_offset,
    tok_per_blk,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    BT: tl.constexpr,
):
    """Zero-atomic block-local monotonic expert ranking (Pass 1 of 3).

    Eliminates hot-expert global atomic contention on CDNA4 (12-14.5x faster
    than raw global atomic_add at 30x+ skew) and preserves monotonic token
    order inside each expert for L2 locality in subsequent UP/DN GEMMs.
    Handles arbitrary expert IDs including duplicates within a row.
    """
    pid = tl.program_id(0)
    t_start = pid * tok_per_blk
    t_end = tl.minimum(t_start + tok_per_blk, n_tokens)
    e_idx = tl.arange(0, E_PAD)
    running = tl.zeros([E_PAD], dtype=tl.int32)
    kk = tl.arange(0, BLOCK_K)
    k_mask = kk[None, :] < TOP_K
    for t0 in range(t_start, t_end, BT):
        ts = t0 + tl.arange(0, BT)
        tm = ts < t_end
        ts64 = ts.to(tl.int64)
        ex = (
            tl.load(
                ids_ptr + ts64[:, None] * TOP_K + kk[None, :],
                mask=tm[:, None] & k_mask,
                other=id_offset - 1,
            )
            - id_offset
        )
        picked_i32 = tl.zeros([BT, E_PAD], dtype=tl.int32)
        for k in tl.static_range(TOP_K):
            ek = tl.sum(tl.where(kk[None, :] == k, ex, 0), axis=1)
            picked_i32 += ((e_idx[None, :] == ek[:, None]) & tm[:, None]).to(tl.int32)
        row_base = tl.cumsum(picked_i32, axis=0) - picked_i32 + running[None, :]
        for k in tl.static_range(TOP_K):
            ek = tl.sum(tl.where(kk[None, :] == k, ex, 0), axis=1)
            rk_k = tl.sum(tl.where(e_idx[None, :] == ek[:, None], row_base, 0), axis=1)
            if k > 0:
                dup_k = tl.sum(
                    ((kk[None, :] < k) & (ex == ek[:, None])).to(tl.int32), axis=1
                )
                rk_k = rk_k + dup_k
            tl.store(ranks_ptr + ts64 * TOP_K + k, rk_k, mask=tm)
        running += tl.sum(picked_i32, axis=0)
    tl.store(bhist_ptr + pid.to(tl.int64) * E + e_idx, running, mask=e_idx < E)


@triton.jit(do_not_specialize=["num_blocks"])
def _hip_expert_ranks_scan_kernel(
    bhist_ptr,
    bbase_ptr,
    counts_ptr,
    num_blocks,
    E: tl.constexpr,
    B_PAD: tl.constexpr,
):
    e = tl.program_id(0)
    b = tl.arange(0, B_PAD)
    m = b < num_blocks
    c = tl.load(bhist_ptr + b * E + e, mask=m, other=0)
    incl = tl.cumsum(c, axis=0)
    tl.store(bbase_ptr + b * E + e, incl - c, mask=m)
    tl.store(counts_ptr + e, tl.sum(c, axis=0))


@triton.jit(do_not_specialize=["n_slots", "id_offset", "chunk_per_blk"])
def _hip_expert_ranks_add_kernel(
    ids_ptr,
    ranks_ptr,
    bbase_ptr,
    n_slots,
    id_offset,
    chunk_per_blk,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n_slots
    ex = tl.load(ids_ptr + i, mask=m, other=id_offset) - id_offset
    blk = i // chunk_per_blk
    base = tl.load(bbase_ptr + blk * E + ex, mask=m, other=0)
    rk = tl.load(ranks_ptr + i, mask=m, other=0)
    tl.store(ranks_ptr + i, rk + base, mask=m)


def _hip_compute_expert_ranks(
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    id_offset: int = 0,
    workspace: dict | None = None,
    key_prefix: str = "hip",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-expert ``(ranks, counts)`` on ROCm/HIP without hot-expert
    global atomic contention."""
    dev = topk_ids.device
    ids_c = topk_ids.contiguous()
    n_tokens, top_k = ids_c.shape
    n_slots = n_tokens * top_k
    counts = _hip_scratch(
        workspace, f"{key_prefix}_counts", (num_experts,), torch.int32, dev
    )
    ranks = _hip_scratch(
        workspace, f"{key_prefix}_ranks", (n_tokens, top_k), torch.int32, dev
    )
    if n_slots == 0:
        counts.zero_()
        return ranks, counts
    if num_experts <= 512 and top_k <= 16:
        bt = 32
        num_blocks = min(512, triton.cdiv(n_tokens, bt))
        tok_per_blk = triton.cdiv(n_tokens, num_blocks)
        chunk_per_blk = tok_per_blk * top_k
        e_pad = max(16, triton.next_power_of_2(num_experts))
        b_pad = max(16, triton.next_power_of_2(num_blocks))
        block_k = max(1, triton.next_power_of_2(top_k))
        bhist = _hip_scratch(
            workspace,
            f"{key_prefix}_bhist",
            (num_blocks, num_experts),
            torch.int32,
            dev,
        )
        bbase = _hip_scratch(
            workspace,
            f"{key_prefix}_bbase",
            (num_blocks, num_experts),
            torch.int32,
            dev,
        )
        _hip_expert_ranks_pass1_kernel[(num_blocks,)](
            ids_c,
            ranks,
            bhist,
            n_tokens,
            id_offset,
            tok_per_blk,
            TOP_K=top_k,
            BLOCK_K=block_k,
            E=num_experts,
            E_PAD=e_pad,
            BT=bt,
            num_warps=4,
        )
        _hip_expert_ranks_scan_kernel[(num_experts,)](
            bhist,
            bbase,
            counts,
            num_blocks,
            E=num_experts,
            B_PAD=b_pad,
            num_warps=4,
        )
        _hip_expert_ranks_add_kernel[(triton.cdiv(n_slots, 256),)](
            ids_c,
            ranks,
            bbase,
            n_slots,
            id_offset,
            chunk_per_blk,
            E=num_experts,
            BLOCK=256,
            num_warps=4,
        )
        return ranks, counts
    counts.zero_()
    _expert_ranks_kernel[(triton.cdiv(n_slots, 256),)](
        ids_c, ranks, counts, n_slots, id_offset, BLOCK=256
    )
    return ranks, counts


def _hip_build_order_and_mtiles(
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    up_bm: int,
    dn_bm: int,
    workspace: dict | None = None,
    *,
    id_offset: int = 0,
):
    """Zero-CPU-sync exact-offset slot sort + per-expert M-tile tables for UP & DN."""
    dev = topk_ids.device
    num_experts = counts.numel()
    counts_c = counts.contiguous()
    n_slots = topk_ids.numel()
    same_bm = up_bm == dn_bm

    off = _hip_scratch(workspace, "hip_off", (num_experts,), torch.int32, dev)
    up_toff = _hip_scratch(
        workspace, "hip_up_toff", (num_experts + 1,), torch.int32, dev
    )
    dn_toff = (
        up_toff
        if same_bm
        else _hip_scratch(
            workspace, "hip_dn_toff", (num_experts + 1,), torch.int32, dev
        )
    )

    if num_experts <= 4096:
        _hip_exact_scan_mtiles_kernel[(1,)](
            counts_c,
            off,
            up_toff,
            dn_toff,
            num_experts,
            UP_BM=up_bm,
            DN_BM=dn_bm,
            SAME_BM=same_bm,
            BLOCK=triton.next_power_of_2(num_experts),
            num_warps=8,
        )
    else:
        off.copy_(torch.cumsum(counts_c, dim=0, dtype=torch.int32) - counts_c)
        up_nt = (counts_c + up_bm - 1) // up_bm
        up_incl = torch.cumsum(up_nt, dim=0, dtype=torch.int32)
        up_toff[:num_experts].copy_(up_incl - up_nt)
        up_toff[num_experts:].copy_(up_incl[-1:])
        if not same_bm:
            dn_nt = (counts_c + dn_bm - 1) // dn_bm
            dn_incl = torch.cumsum(dn_nt, dim=0, dtype=torch.int32)
            dn_toff[:num_experts].copy_(dn_incl - dn_nt)
            dn_toff[num_experts:].copy_(dn_incl[-1:])

    # Exact upper bound on sum_e ceil(c_e / BM) given sum_e c_e == n_slots.
    up_max_tiles = min(n_slots, n_slots // up_bm + num_experts)
    up_te = _hip_scratch(workspace, "hip_up_te", (up_max_tiles,), torch.int32, dev)
    up_tm0 = _hip_scratch(workspace, "hip_up_tm0", (up_max_tiles,), torch.int32, dev)
    if same_bm:
        dn_max_tiles, dn_te, dn_tm0 = up_max_tiles, up_te, up_tm0
    else:
        dn_max_tiles = min(n_slots, n_slots // dn_bm + num_experts)
        dn_te = _hip_scratch(workspace, "hip_dn_te", (dn_max_tiles,), torch.int32, dev)
        dn_tm0 = _hip_scratch(
            workspace, "hip_dn_tm0", (dn_max_tiles,), torch.int32, dev
        )

    _hip_fill_mtiles_kernel[(num_experts,)](
        counts_c,
        up_toff,
        up_te,
        up_tm0,
        dn_toff,
        dn_te,
        dn_tm0,
        UP_BM=up_bm,
        DN_BM=dn_bm,
        SAME_BM=same_bm,
        BLOCK=256,
        num_warps=4,
    )

    order = _hip_scratch(workspace, "hip_order", (n_slots,), torch.int32, dev)
    top_k = topk_ids.shape[1]
    ids_src = topk_ids if topk_ids.stride(1) == 1 else topk_ids.contiguous()
    rk_src = ranks if ranks.stride(1) == 1 else ranks.contiguous()
    contig_ids = (ids_src.stride(0) == top_k) and (rk_src.stride(0) == top_k)
    R = 256
    _hip_slot_order_kernel[(triton.cdiv(n_slots, R),)](
        ids_src,
        rk_src,
        off,
        order,
        n_slots,
        ids_src.stride(0),
        rk_src.stride(0),
        id_offset,
        TOP_K=top_k,
        CONTIG_IDS=contig_ids,
        R=R,
        num_warps=4,
    )
    # Both projections consume the same ordered slots with their own tile map.
    up = (order, off, counts_c, up_te, up_tm0, up_toff[num_experts:])
    down = (order, off, counts_c, dn_te, dn_tm0, dn_toff[num_experts:])
    return up, up_max_tiles, down, dn_max_tiles


@triton.jit
def _hip_mtile_coords(
    pid_raw,
    total_tiles,
    num_pn: tl.constexpr,
    GROUP_M: tl.constexpr,
    tile_e_ptr,
    tile_m0_ptr,
    cnt_ptr,
    off_ptr,
):
    """Map an in-bounds XCD program to its expert and M-tile row range."""
    total_pids = total_tiles * num_pn
    pid = _hip_xcd_remap(pid_raw, total_pids, 8)
    if GROUP_M > 1:
        num_pid_in_group = GROUP_M * num_pn
        group_id = pid // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size_m = tl.minimum(total_tiles - first_m, GROUP_M)
        in_group = pid % num_pid_in_group
        t_idx = first_m + (in_group % group_size_m)
        pn = in_group // group_size_m
    else:
        t_idx = pid // num_pn
        pn = pid % num_pn

    e = tl.load(tile_e_ptr + t_idx)
    m0 = tl.load(tile_m0_ptr + t_idx)
    cnt = tl.load(cnt_ptr + e)
    base64 = tl.load(off_ptr + e).to(tl.int64) + m0.to(tl.int64)
    e64 = e.to(tl.int64)
    rem = cnt - m0
    return pn, base64, e64, rem


@triton.jit(do_not_specialize=["n_k"])
def _hip_bf16_up_dual_kernel(
    x_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    h_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    n_k,
    x_stride_t,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    ROUND_GU: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    n0 = pn * BNH
    rn = n0 + tl.arange(0, BNH)
    rk = tl.arange(0, BK)

    # Tail lanes clamp to slot 0 (valid row 0 of x_ptr) so the K-loop stays
    # unmasked; only valid rows (rm_loc < rem) are written back to h_ptr.
    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    if INT32_X:
        a_ptrs = x_ptr + ((s // TOP_K) * x_stride_t)[:, None] + rk[None, :]
    else:
        a_ptrs = x_ptr + (s // TOP_K).to(tl.int64)[:, None] * x_stride_t + rk[None, :]
    w_base = w_ptr + e64 * (2 * INTER) * D
    wg_ptrs = w_base + (2 * rn[None, :]) * D + rk[:, None]
    wu_ptrs = w_base + (2 * rn[None, :] + 1) * D + rk[:, None]

    ag = tl.zeros((BM, BNH), dtype=tl.float32)
    au = tl.zeros((BM, BNH), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        wg = tl.load(wg_ptrs + koff)
        wu = tl.load(wu_ptrs + koff)
        ag = tl.dot(a, wg, ag)
        au = tl.dot(a, wu, au)
    if ROUND_GU:
        ag = ag.to(tl.bfloat16).to(tl.float32)
        au = au.to(tl.bfloat16).to(tl.float32)
    h = _hip_swiglu7_bf16(ag, au, neg_alpha_log2e, g_floor, limit)
    tl.store(
        (h_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        h,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _hip_bf16_up_sacc_kernel(
    x_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    h_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    n_k,
    x_stride_t,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    ROUND_GU: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    """Single-accumulator 256x256 BF16 up GEMM + SwiGLU7 for gfx950 (CDNA4).

    Passing ``n_k`` as a non-specialized runtime scalar prevents LLVM from
    fully unrolling the 8-step K-loop (D=512, BK=64), dropping VGPR spills from
    45-81 to 0 and unlocking 256x256 W8 S2 with direct global-to-LDS DMA.
    """
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    BN: tl.constexpr = 2 * BNH
    rn2 = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    if INT32_X:
        a_ptrs = x_ptr + ((s // TOP_K) * x_stride_t)[:, None] + rk[None, :]
    else:
        a_ptrs = x_ptr + (s // TOP_K).to(tl.int64)[:, None] * x_stride_t + rk[None, :]
    w_ptrs = (w_ptr + e64 * (2 * INTER) * D) + rn2[None, :] * D + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        w = tl.load(w_ptrs + koff)
        acc = tl.dot(a, w, acc)

    if ROUND_GU:
        # Split in BF16 to halve epilogue LDS shuffle bandwidth before FP32 SwiGLU7.
        g_bf, u_bf = tl.split(tl.reshape(acc.to(tl.bfloat16), (BM, BNH, 2)))
        g = g_bf.to(tl.float32)
        u = u_bf.to(tl.float32)
    else:
        g, u = tl.split(tl.reshape(acc, (BM, BNH, 2)))
    h = _hip_swiglu7_bf16(g, u, neg_alpha_log2e, g_floor, limit)
    rn = pn * BNH + tl.arange(0, BNH)
    tl.store(
        (h_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        h,
        mask=mask[:, None],
    )


@triton.jit
def _hip_bf16_dn_kernel(
    h_ptr,
    w_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    y_ptr,
    D: tl.constexpr,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = D // BN
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    # Every active tile has rem >= 1, so clamping tail rows to 0 stays in-bounds
    # and removes per-element masking from the K-loop.
    rm_safe = tl.where(mask, rm_loc, 0)
    n0 = pn * BN
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = (h_ptr + base64 * INTER) + rm_safe[:, None] * INTER + rk[None, :]
    b_ptrs = (w_ptr + e64 * D * INTER) + rn[None, :] * INTER + rk[:, None]
    n_k: tl.constexpr = INTER // BK

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in range(n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        b = tl.load(b_ptrs + koff)
        acc = tl.dot(a, b, acc)

    s64 = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0).to(tl.int64)
    tl.store(
        y_ptr + s64[:, None] * D + rn[None, :],
        acc.to(tl.bfloat16),
        mask=mask[:, None],
    )


_HIP_BF16_MOE_WORKSPACE_MAX_BYTES = 8 << 30


def _hip_moe_bf16_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    alpha: float,
    limit: float,
    *,
    round_gu_bf16: bool = False,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    id_offset: int = 0,
    own_start: int | None = None,
    _max_workspace_bytes: int | None = None,
) -> torch.Tensor:
    tokens_src = tokens if tokens.stride(1) == 1 else tokens.contiguous()
    w13_c = w13.contiguous()
    w2_c = w2.contiguous()
    n, d = tokens_src.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    n2 = w13_c.shape[1]
    inter = n2 // 2
    if d < 64 or d % 64 != 0 or inter < 64 or n2 % 128 != 0:
        raise ValueError(
            f"HIP MAGI-2 grouped GEMMs require head_dim ({d}) % 64 == 0 and "
            f"2*inter ({n2}) % 128 == 0"
        )
    own_lo, own_hi = _validate_moe_out_buffers(
        tokens_src, n, d, out, own_out, own_rank, t_local, own_start
    )
    dev = tokens_src.device
    m_slots = n * top_k
    if m_slots == 0:
        return _empty_moe_output(tokens_src, out, own_out)

    # Cap per-chunk up/down scratch to avoid 22+ GiB single-allocation OOMs at 30s.
    budget = (
        _HIP_BF16_MOE_WORKSPACE_MAX_BYTES
        if _max_workspace_bytes is None
        else _max_workspace_bytes
    )
    bytes_per_tok = top_k * (inter + d) * 2
    max_tokens = max(1, budget // max(bytes_per_tok, 1))
    if n > max_tokens:
        _check_chunk_aliasing(
            "_hip_moe_bf16_ranked", tokens_src, out, own_out, own_lo, own_hi
        )
        if out is None:
            out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
        n_chunks = (n + max_tokens - 1) // max_tokens
        chunk_tokens = (n + n_chunks - 1) // n_chunks
        rank_ws = (
            workspace.setdefault("_hip_chunk_ranks_ws", {})
            if workspace is not None
            else None
        )
        for c0 in range(0, n, chunk_tokens):
            c1 = min(c0 + chunk_tokens, n)
            c_own, c_own_start = _chunk_owned_rows(own_out, own_lo, own_hi, c0, c1)
            c_ranks, c_counts = _hip_compute_expert_ranks(
                topk_ids[c0:c1],
                num_experts,
                id_offset=id_offset,
                workspace=rank_ws,
            )
            _hip_moe_bf16_ranked(
                tokens_src[c0:c1],
                topk_ids[c0:c1],
                c_ranks,
                c_counts,
                topk_weights[c0:c1],
                w13_c,
                w2_c,
                alpha,
                limit,
                round_gu_bf16=round_gu_bf16,
                out=out[c0:c1],
                workspace=workspace,
                own_out=c_own,
                own_start=c_own_start,
                id_offset=id_offset,
                _max_workspace_bytes=budget,
            )
        return out

    avg_m = m_slots / max(num_experts, 1)
    up_bk = 64
    use_up_sacc_256 = (
        inter >= 128
        and inter % 128 == 0
        and avg_m > 128.0
        and m_slots * (inter // 128) >= 65536
    )
    if use_up_sacc_256:
        up_bm, up_bnh, up_group_m = 256, 128, 10
    elif m_slots < 4096 or avg_m <= 64.0:
        up_bm, up_bnh, up_group_m = 64, 64, 4
    else:
        up_bm, up_bnh, up_group_m = 128, 64, 16

    dn_bk = 64
    if d >= 256 and d % 256 == 0 and avg_m > 128.0 and m_slots * (d // 256) >= 65536:
        dn_bm, dn_bn, dn_warps, dn_group_m = 256, 256, 8, 1
        dn_extra = {"waves_per_eu": 2}
    else:
        dn_bn = 128 if d >= 128 and d % 128 == 0 else 64
        dn_warps, dn_group_m = 4, 4
        dn_bm = 64 if (m_slots < 4096 or avg_m <= 64.0) else 128
        dn_extra = {}

    counts_c = counts.contiguous()
    up_tiles, up_max_tiles, dn_tiles, dn_max_tiles = _hip_build_order_and_mtiles(
        topk_ids,
        ranks,
        counts_c,
        up_bm,
        dn_bm,
        workspace=workspace,
        id_offset=id_offset,
    )

    h = _hip_scratch(workspace, "hip_hidden", (m_slots, inter), torch.bfloat16, dev)
    y = _hip_scratch(workspace, "hip_down", (m_slots, d), torch.bfloat16, dev)

    x_stride_t = tokens_src.stride(0)
    int32_x = ((n - 1) * x_stride_t + d) < (1 << 31)
    neg_alpha_log2e = -float(alpha) * 1.4426950408889634
    g_floor = -95.0 / max(abs(float(alpha)), 1e-6)
    n_k_up = d // up_bk

    up_kernel = (
        _hip_bf16_up_sacc_kernel if use_up_sacc_256 else _hip_bf16_up_dual_kernel
    )
    up_extra = {"waves_per_eu": 1} if use_up_sacc_256 else {}
    up_kernel[(up_max_tiles * (inter // up_bnh),)](
        tokens_src,
        w13_c,
        *up_tiles,
        h,
        neg_alpha_log2e,
        g_floor,
        float(limit),
        n_k_up,
        x_stride_t,
        D=d,
        INTER=inter,
        TOP_K=top_k,
        BM=up_bm,
        BNH=up_bnh,
        BK=up_bk,
        ROUND_GU=round_gu_bf16,
        GROUP_M=up_group_m,
        INT32_X=int32_x,
        num_warps=8 if use_up_sacc_256 else 4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        **up_extra,
    )

    _hip_bf16_dn_kernel[(dn_max_tiles * (d // dn_bn),)](
        h,
        w2_c,
        *dn_tiles,
        y,
        D=d,
        INTER=inter,
        BM=dn_bm,
        BN=dn_bn,
        BK=dn_bk,
        GROUP_M=dn_group_m,
        num_warps=dn_warps,
        num_stages=2,
        matrix_instr_nonkdim=16,
        **dn_extra,
    )

    if out is None:
        out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
    _hip_launch_combine(
        y,
        topk_weights,
        out,
        own_out=own_out,
        own_rank=own_rank,
        t_local=t_local,
        own_start=own_start,
    )
    return out


# --------------------------------------------------------------------------- #
# ROCm / HIP quantization for FP8 and MXFP4 A8W4.
# --------------------------------------------------------------------------- #
@triton.jit(do_not_specialize=["x_stride_t"])
def _hip_quantize_rows_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    x_stride_t,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    m = k < K
    x = tl.load(x_ptr + row * x_stride_t.to(tl.int64) + k, mask=m, other=0.0).to(
        tl.float32
    )
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    q = (x * (1.0 / scale)).to(tl.float8e4nv)
    tl.store(q_ptr + row * K + k, q, mask=m)
    tl.store(s_ptr + row, scale)


@triton.jit
def _hip_f32_pair_to_fp8x2_u16(lo, hi, scale_f32):
    """Hardware gfx950 FP32-pair -> packed E4M3FN FP8x2 (u16, 1 inst/pair, RNE)."""
    return tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp8_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        args=[lo, hi, scale_f32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint16)


@triton.jit
def _hip_e8m0_from_amax_fp8(amax):
    """Exact OCP MXFP8 E8M0 scale from block ``amax``."""
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp = ((bits + 0x007FFFFF) >> 23) & 0xFF
    exp = tl.where(amax == 0.0, 127, tl.minimum(tl.maximum(exp, 1), 253))
    s_f32 = (exp << 23).to(tl.float32, bitcast=True)
    return exp.to(tl.uint8), s_f32


@triton.jit
def _hip_mxfp8_quant_tile(h, BM: tl.constexpr, BNH: tl.constexpr):
    """Quantize a [BM, BNH] fp32 tile to OCP MXFP8 (E4M3 + 1x32 E8M0 scale)."""
    h3 = tl.reshape(h, (BM, BNH // 32, 32))
    amax = tl.max(tl.abs(h3), axis=2)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp = ((bits + 0x007FFFFF) >> 23) & 0xFF
    exp = tl.where(amax == 0.0, 127, tl.minimum(tl.maximum(exp, 1), 253))
    # 1 / 2^(exp - 127) = 2^(254 - exp) -> exact bitcast with zero FP32 division.
    inv_exp = 254 - exp
    inv_scale = tl.where(amax == 0.0, 0.0, (inv_exp << 23).to(tl.float32, bitcast=True))
    hq = (h3 * inv_scale[:, :, None]).to(tl.float8e4nv)
    return tl.reshape(hq, (BM, BNH)), exp.to(tl.uint8)


@triton.jit(do_not_specialize=["n_rows", "x_stride_t"])
def _hip_quantize_mxfp8_2d_hw_kernel(
    x_ptr,
    q_u16_ptr,
    s_ptr,
    n_rows,
    x_stride_t,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-pass strided BF16 -> OCP MXFP8 using gfx950 ``v_cvt_scalef32_pk_fp8_f32``."""
    pid = tl.program_id(0).to(tl.int64)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rm < n_rows
    NB: tl.constexpr = K // 32
    s_m = x_stride_t.to(tl.int64)
    x = tl.load(
        x_ptr + rm[:, None] * s_m + tl.arange(0, K)[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    x32 = tl.reshape(x, (BLOCK_M, NB, 32))
    amax = tl.max(tl.abs(x32), axis=2)
    exp_u8, s_f32 = _hip_e8m0_from_amax_fp8(amax)
    s_b = tl.broadcast_to(s_f32[:, :, None], (BLOCK_M, NB, 16))
    lo, hi = tl.split(tl.reshape(x32, (BLOCK_M, NB, 16, 2)))
    pk = tl.reshape(_hip_f32_pair_to_fp8x2_u16(lo, hi, s_b), (BLOCK_M, K // 2))
    tl.store(
        q_u16_ptr + rm[:, None] * (K // 2) + tl.arange(0, K // 2)[None, :],
        pk,
        mask=mask[:, None],
    )
    tl.store(
        s_ptr + rm[:, None] * NB + tl.arange(0, NB)[None, :],
        exp_u8,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_rows", "x_stride_t"])
def _hip_quantize_mxfp8_2d_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_rows,
    x_stride_t,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rm < n_rows
    rk = tl.arange(0, K)
    x = tl.load(
        x_ptr + rm[:, None] * x_stride_t + rk[None, :], mask=mask[:, None], other=0.0
    )
    q, s = _hip_mxfp8_quant_tile(x.to(tl.float32), BLOCK_M, K)
    tl.store(q_ptr + rm[:, None] * K + rk[None, :], q, mask=mask[:, None])
    ks = tl.arange(0, K // 32)
    tl.store(s_ptr + rm[:, None] * (K // 32) + ks[None, :], s, mask=mask[:, None])


def _hip_quantize_mxfp8_2d(
    x: torch.Tensor, *, workspace: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 32-element groups, splitting wide inputs into contiguous rows."""
    rows, k = x.shape
    if k % 32:
        raise ValueError(f"MXFP8 requires K ({k}) divisible by 32")
    q = _hip_scratch(
        workspace, "hip_mxfp8_xq", (rows, k), torch.float8_e4m3fn, x.device
    )
    s = _hip_scratch(workspace, "hip_mxfp8_xs", (rows, k // 32), torch.uint8, x.device)
    packed = is_gfx95_device(x.device)
    kernel = (
        _hip_quantize_mxfp8_2d_hw_kernel if packed else _hip_quantize_mxfp8_2d_kernel
    )
    q_dst = q.view(torch.uint16) if packed else q
    if k <= 512 and (k & (k - 1)) == 0:
        src = x if x.stride(1) == 1 else x.contiguous()
        bm, width, stride, s_dst = 16, k, src.stride(0), s
    else:
        width = next(w for w in (256, 128, 64, 32) if k % w == 0)
        rows *= k // width
        bm, stride = 32, width
        src = x.contiguous().view(rows, width)
        q_dst = q_dst.view(rows, width // 2 if packed else width)
        s_dst = s.view(rows, width // 32)
    kernel[(triton.cdiv(rows, bm),)](
        src,
        q_dst,
        s_dst,
        rows,
        stride,
        BLOCK_M=bm,
        num_warps=4,
        K=width,
    )
    return q, s


@torch.no_grad()
def _quantize_fp8_rows(
    weight: torch.Tensor, chunk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    s = torch.empty(weight.shape[:2], dtype=torch.float32, device=weight.device)
    for i in range(0, weight.shape[0], chunk):
        w = weight[i : i + chunk].float()
        scale = (w.abs().amax(-1) / FP8_MAX).clamp_min(_AMAX_FLOOR)
        q[i : i + chunk] = (w / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        s[i : i + chunk] = scale
    return q, s


def magi2_quantize_w13_fp8(
    w13: torch.Tensor, chunk: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[E, 2I, D]`` -> (FP8 e4m3fn weights, fp32 ``[E, 2I]`` per-row scales)."""
    return _quantize_fp8_rows(w13, chunk)


def magi2_quantize_w2_fp8(
    w2: torch.Tensor, chunk: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[E, D, I]`` -> (FP8 e4m3fn weights, fp32 ``[E, D]`` per-row scales)."""
    return _quantize_fp8_rows(w2, chunk)


def _quantize_mxfp4_3d(
    w: torch.Tensor, *, chunk: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP4 (E2M1 packed 2-per-byte uint8 + 1x32 E8M0 uint8 scale)."""
    e, n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"MXFP4 requires K ({k}) divisible by 32")
    dev = w.device
    packed = torch.empty((e, n, k // 2), dtype=torch.uint8, device=dev)
    scales = torch.empty((e, n, k // 32), dtype=torch.uint8, device=dev)
    for i in range(0, e, chunk):
        sl = slice(i, min(i + chunk, e))
        ce = sl.stop - sl.start
        wf = w[sl].float().view(ce, n, k // 32, 32)
        amax = wf.abs().amax(dim=-1)
        scaled = (amax / 6.0).clamp(min=2.0**-126)
        bits = scaled.view(torch.int32)
        exp = ((bits + 0x007FFFFF) >> 23) & 0xFF
        exp = torch.where(amax == 0, torch.full_like(exp, 127), exp)
        scale = (exp << 23).view(torch.float32)
        vals = torch.where(
            amax.unsqueeze(-1) == 0, torch.zeros_like(wf), wf / scale.unsqueeze(-1)
        )
        sign = (vals < 0).to(torch.uint8) << 3
        av = vals.abs()
        q = (
            (av >= 0.25).to(torch.uint8)
            + (av >= 0.75).to(torch.uint8)
            + (av >= 1.25).to(torch.uint8)
            + (av >= 1.75).to(torch.uint8)
            + (av >= 2.50).to(torch.uint8)
            + (av >= 3.50).to(torch.uint8)
            + (av >= 5.00).to(torch.uint8)
        )
        code = (sign | q).view(ce, n, k // 2, 2)
        packed[sl] = code[..., 0] | (code[..., 1] << 4)
        scales[sl] = exp.to(torch.uint8)
    return packed, scales


@triton.jit(do_not_specialize=["n_k"])
def _hip_fp8_up_sacc_mtile_kernel(
    xq_ptr,
    xs_ptr,
    w13_ptr,
    w13s_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    hq_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    inv_h_scale,
    n_k,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    """M-tile parallel single-accumulator FP8 up GEMM + SwiGLU7 for gfx950."""
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    BN: tl.constexpr = 2 * BNH
    rn2 = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    row = s // TOP_K
    if INT32_X:
        a_ptrs = xq_ptr + (row * D)[:, None] + rk[None, :]
        xs = tl.load(xs_ptr + row, mask=mask, other=0.0)
    else:
        row64 = row.to(tl.int64)
        a_ptrs = xq_ptr + row64[:, None] * D + rk[None, :]
        xs = tl.load(xs_ptr + row64, mask=mask, other=0.0)

    w_ptrs = (w13_ptr + e64 * (2 * INTER) * D) + rn2[:, None] * D + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        w = tl.load(w_ptrs + koff)
        acc = tl.dot(a, tl.trans(w), acc)

    ws = tl.load((w13s_ptr + e64 * (2 * INTER)) + rn2)
    acc = acc * (xs[:, None] * ws[None, :])
    g, u = tl.split(tl.reshape(acc, (BM, BNH, 2)))
    g = tl.maximum(tl.minimum(g, limit), g_floor)
    u = tl.maximum(tl.minimum(u, limit), -limit)
    den = 1.0 + tl.math.exp2(neg_alpha_log2e * g)
    inv = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    hq = (g * inv * ((u + 1.0) * inv_h_scale)).to(tl.float8e4nv)
    rn = pn * BNH + tl.arange(0, BNH)
    tl.store(
        (hq_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        hq,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _hip_fp8_up_dual_mtile_kernel(
    xq_ptr,
    xs_ptr,
    w13_ptr,
    w13s_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    hq_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    inv_h_scale,
    n_k,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    INT32_X: tl.constexpr = True,
):
    """M-tile parallel dual-accumulator FP8 up GEMM + SwiGLU7 for small shapes."""
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    rn = pn * BNH + tl.arange(0, BNH)
    rk = tl.arange(0, BK)

    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    row = s // TOP_K
    if INT32_X:
        a_ptrs = xq_ptr + (row * D)[:, None] + rk[None, :]
        xs = tl.load(xs_ptr + row, mask=mask, other=0.0)
    else:
        row64 = row.to(tl.int64)
        a_ptrs = xq_ptr + row64[:, None] * D + rk[None, :]
        xs = tl.load(xs_ptr + row64, mask=mask, other=0.0)

    w_base = w13_ptr + e64 * (2 * INTER) * D
    wg_ptrs = w_base + (2 * rn[:, None]) * D + rk[None, :]
    wu_ptrs = w_base + (2 * rn[:, None] + 1) * D + rk[None, :]

    ag = tl.zeros((BM, BNH), dtype=tl.float32)
    au = tl.zeros((BM, BNH), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        ag = tl.dot(a, tl.trans(tl.load(wg_ptrs + koff)), ag)
        au = tl.dot(a, tl.trans(tl.load(wu_ptrs + koff)), au)

    ws_base = w13s_ptr + e64 * (2 * INTER)
    wgs = tl.load(ws_base + 2 * rn)
    wus = tl.load(ws_base + 2 * rn + 1)
    g = tl.maximum(tl.minimum(ag * (xs[:, None] * wgs[None, :]), limit), g_floor)
    u = tl.maximum(tl.minimum(au * (xs[:, None] * wus[None, :]), limit), -limit)
    den = 1.0 + tl.math.exp2(neg_alpha_log2e * g)
    inv = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    hq = (g * inv * ((u + 1.0) * inv_h_scale)).to(tl.float8e4nv)
    tl.store(
        (hq_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        hq,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _hip_fp8_dn_mtile_kernel(
    hq_ptr,
    w_ptr,
    ws_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    y_ptr,
    h_scale,
    n_k,
    D: tl.constexpr,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """M-tile parallel FP8 down GEMM with unmasked K-loop and column-major B."""
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = D // BN
    total_pids = total_tiles * num_pn
    pid_raw = tl.program_id(0)
    if pid_raw >= total_pids:
        return
    pn, base64, e64, rem = _hip_mtile_coords(
        pid_raw, total_tiles, num_pn, GROUP_M, tile_e_ptr, tile_m0_ptr, cnt_ptr, off_ptr
    )

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    rm_safe = tl.where(mask, rm_loc, 0)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = (hq_ptr + base64 * INTER) + rm_safe[:, None] * INTER + rk[None, :]
    b_ptrs = (w_ptr + e64 * D * INTER) + rn[None, :] * INTER + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        b = tl.load(b_ptrs + koff)
        acc = tl.dot(a, b, acc)

    ws = tl.load((ws_ptr + e64 * D) + rn) * h_scale
    acc = acc * ws[None, :]
    s64 = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0).to(tl.int64)
    tl.store(
        y_ptr + s64[:, None] * D + rn[None, :],
        acc.to(tl.bfloat16),
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _hip_w8a16_up_mtile_kernel(
    x_ptr,
    w13_ptr,
    w13s_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    h_ptr,
    neg_alpha_log2e,
    g_floor,
    limit,
    n_k,
    x_stride_t,
    D: tl.constexpr,
    INTER: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BNH: tl.constexpr,
    BK: tl.constexpr,
):
    """Zero-extra-VRAM W8A16 up GEMM + SwiGLU7 for small non-video MoE tails.

    Reads BF16 activations and rowwise FP8 expert weights, dequantizes weights
    to BF16 in registers, runs exact FP32->BF16 SwiGLU7 (no static-bound FP8
    intermediate quantization), and writes BF16 hidden activations.
    """
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = INTER // BNH
    total_pids = total_tiles * num_pn
    pid = tl.program_id(0)
    if pid >= total_pids:
        return
    t_idx = pid // num_pn
    pn = pid % num_pn

    e = tl.load(tile_e_ptr + t_idx)
    m0 = tl.load(tile_m0_ptr + t_idx)
    cnt = tl.load(cnt_ptr + e)
    base64 = tl.load(off_ptr + e).to(tl.int64) + m0.to(tl.int64)
    e64 = e.to(tl.int64)
    rem = cnt - m0

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    BN: tl.constexpr = 2 * BNH
    rn2 = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    s = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0)
    row64 = (s // TOP_K).to(tl.int64)
    a_ptrs = x_ptr + row64[:, None] * x_stride_t + rk[None, :]
    w_ptrs = (w13_ptr + e64 * (2 * INTER) * D) + rn2[:, None] * D + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        w = tl.load(w_ptrs + koff).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    ws = tl.load((w13s_ptr + e64 * (2 * INTER)) + rn2)
    acc = acc * ws[None, :]
    g_bf, u_bf = tl.split(tl.reshape(acc.to(tl.bfloat16), (BM, BNH, 2)))
    h = _hip_swiglu7_bf16(
        g_bf.to(tl.float32), u_bf.to(tl.float32), neg_alpha_log2e, g_floor, limit
    )
    rn = pn * BNH + tl.arange(0, BNH)
    tl.store(
        (h_ptr + base64 * INTER) + rm_loc[:, None] * INTER + rn[None, :],
        h,
        mask=mask[:, None],
    )


@triton.jit(do_not_specialize=["n_k"])
def _hip_w8a16_dn_mtile_kernel(
    h_ptr,
    w_ptr,
    ws_ptr,
    order_ptr,
    off_ptr,
    cnt_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    n_tiles_ptr,
    y_ptr,
    n_k,
    D: tl.constexpr,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Zero-extra-VRAM W8A16 down GEMM for small non-video MoE tails."""
    total_tiles = tl.load(n_tiles_ptr)
    num_pn: tl.constexpr = D // BN
    total_pids = total_tiles * num_pn
    pid = tl.program_id(0)
    if pid >= total_pids:
        return
    t_idx = pid // num_pn
    pn = pid % num_pn

    e = tl.load(tile_e_ptr + t_idx)
    m0 = tl.load(tile_m0_ptr + t_idx)
    cnt = tl.load(cnt_ptr + e)
    base64 = tl.load(off_ptr + e).to(tl.int64) + m0.to(tl.int64)
    e64 = e.to(tl.int64)
    rem = cnt - m0

    rm_loc = tl.arange(0, BM)
    mask = rm_loc < rem
    rm_safe = tl.where(mask, rm_loc, 0)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = (h_ptr + base64 * INTER) + rm_safe[:, None] * INTER + rk[None, :]
    b_ptrs = (w_ptr + e64 * D * INTER) + rn[:, None] * INTER + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in tl.range(0, n_k):
        koff = ki * BK
        a = tl.load(a_ptrs + koff)
        b = tl.load(b_ptrs + koff).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(b), acc)

    ws = tl.load((ws_ptr + e64 * D) + rn)
    acc = acc * ws[None, :]
    s64 = tl.load((order_ptr + base64) + rm_loc, mask=mask, other=0).to(tl.int64)
    tl.store(
        y_ptr + s64[:, None] * D + rn[None, :],
        acc.to(tl.bfloat16),
        mask=mask[:, None],
    )


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False

    def _byte_bounds(t: torch.Tensor) -> tuple[int, int]:
        ptr = t.data_ptr()
        esz = t.element_size()
        lo_off = 0
        hi_off = 0
        for size, stride in zip(t.shape, t.stride(), strict=True):
            if size > 1:
                span = (size - 1) * stride * esz
                if span < 0:
                    lo_off += span
                else:
                    hi_off += span
        return ptr + lo_off, ptr + hi_off + esz

    a_lo, a_hi = _byte_bounds(a)
    b_lo, b_hi = _byte_bounds(b)
    return not (a_hi <= b_lo or b_hi <= a_lo)


def _normalize_tail_ranges(
    n: int,
    tail_start: int | None = None,
    tail_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Normalize ``tail_start`` or disjoint ``tail_ranges`` into sorted, merged
    ``(lo, hi)`` spans inside ``[0, n)``."""
    if n <= 0:
        return ()
    if tail_ranges is not None:
        clamped = sorted(
            (max(0, int(lo)), min(n, int(hi)))
            for lo, hi in tail_ranges
            if int(lo) < int(hi)
        )
        merged: list[tuple[int, int]] = []
        for lo, hi in clamped:
            if lo >= hi:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return tuple(merged)
    if tail_start is not None and 0 <= tail_start < n:
        return ((int(tail_start), n),)
    return ()


def _hip_combine_tail(
    y_tail: torch.Tensor,
    tail_w: torch.Tensor,
    tail_start: int,
    n: int,
    out: torch.Tensor,
    *,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
) -> None:
    """Combine tail-bypass expert outputs into ``out`` (and ``own_out`` for SPLIT_OWN)."""
    split_own = own_out is not None and own_rank >= 0 and t_local > 0
    if not split_own:
        _hip_launch_combine(y_tail, tail_w, out[tail_start:n])
        return

    top_k = tail_w.shape[1]
    own_lo = own_rank * t_local
    own_hi = own_lo + t_local
    # Partition [tail_start, n) into pre-own -> out, own -> own_out, post-own -> out.
    for lo, hi, dst in (
        (tail_start, min(n, own_lo), out),
        (max(tail_start, own_lo), min(n, own_hi), own_out),
        (max(tail_start, own_hi), n, out),
    ):
        if lo >= hi:
            continue
        rel_lo = lo - tail_start
        rel_hi = hi - tail_start
        dst_slice = dst[lo - own_lo : hi - own_lo] if dst is own_out else dst[lo:hi]
        _hip_launch_combine(
            y_tail[rel_lo * top_k : rel_hi * top_k],
            tail_w[rel_lo:rel_hi],
            dst_slice,
        )


def _hip_moe_bf16_tail(
    tokens_src: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    alpha: float,
    limit: float,
    num_experts: int,
    tail_start: int,
    out: torch.Tensor,
    *,
    tail_end: int | None = None,
    weight_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    round_gu_bf16: bool = True,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    id_offset: int = 0,
) -> None:
    """Run non-video rows with BF16 activations and BF16 or dequantized FP8 weights."""
    n, d = tokens_src.shape
    end = n if tail_end is None else min(tail_end, n)
    n_tail = end - tail_start
    if n_tail <= 0:
        return
    top_k = topk_ids.shape[1]
    inter = w13.shape[1] // 2
    dev = tokens_src.device

    tail_tok = tokens_src[tail_start:end]
    tail_ids = topk_ids[tail_start:end].contiguous()
    tail_w = topk_weights[tail_start:end]
    m_tail = n_tail * top_k

    # Keep the two scratch namespaces separate from the video ranks.
    if weight_scales is None:
        rank_ws = (
            workspace.setdefault("_hip_tail_ranks_ws", {})
            if workspace is not None
            else None
        )
        rank_prefix = "hip"
        bm = 64 if m_tail >= 4096 and m_tail > 32 * max(num_experts, 1) else 16
    else:
        rank_ws, rank_prefix, bm = workspace, "hip_tail", 16
    tail_ranks, tail_counts = _hip_compute_expert_ranks(
        tail_ids,
        num_experts,
        id_offset=id_offset,
        workspace=rank_ws,
        key_prefix=rank_prefix,
    )
    up_tiles, up_max_tiles, dn_tiles, dn_max_tiles = _hip_build_order_and_mtiles(
        tail_ids,
        tail_ranks,
        tail_counts,
        bm,
        bm,
        workspace=workspace,
        id_offset=id_offset,
    )

    h_tail = _hip_scratch(workspace, "hip_hidden", (m_tail, inter), torch.bfloat16, dev)
    y_tail = _hip_scratch(workspace, "hip_down", (m_tail, d), torch.bfloat16, dev)
    neg_alpha_log2e = -float(alpha) * 1.4426950408889634
    g_floor = -95.0 / max(abs(float(alpha)), 1e-6)
    x_stride_t = tail_tok.stride(0)
    dn_bn = 128 if d >= 128 and d % 128 == 0 else 64
    config = dict(
        D=d,
        INTER=inter,
        BM=bm,
        BK=64,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    if weight_scales is None:
        up, down = _hip_bf16_up_dual_kernel, _hip_bf16_dn_kernel
        up_weights, down_weights = (w13.contiguous(),), (w2.contiguous(),)
        config["GROUP_M"] = 1
        up_extra = dict(
            ROUND_GU=round_gu_bf16, INT32_X=(n_tail - 1) * x_stride_t + d < (1 << 31)
        )
        down_extra = ()
    else:
        up, down = _hip_w8a16_up_mtile_kernel, _hip_w8a16_dn_mtile_kernel
        up_weights, down_weights = (w13, weight_scales[0]), (w2, weight_scales[1])
        up_extra = {}
        down_extra = (inter // 64,)

    up[(up_max_tiles * (inter // 64),)](
        tail_tok,
        *up_weights,
        *up_tiles,
        h_tail,
        neg_alpha_log2e,
        g_floor,
        float(limit),
        d // 64,
        x_stride_t,
        TOP_K=top_k,
        BNH=64,
        **config,
        **up_extra,
    )
    down[(dn_max_tiles * (d // dn_bn),)](
        h_tail,
        *down_weights,
        *dn_tiles,
        y_tail,
        *down_extra,
        BN=dn_bn,
        **config,
    )

    _hip_combine_tail(
        y_tail,
        tail_w,
        tail_start,
        end,
        out,
        own_out=own_out,
        own_rank=own_rank,
        t_local=t_local,
    )


# ROCm Triton specializes tt.pointer_range=32 (32-bit SRD buffer ops) only when
# tensor storage stays within MAX_INT_32 = 2^31 - 1 (2 GiB) for signed offsets
# (amd_compiler.py). Once BF16 y [m_slots, d] crosses 2 GiB (or FP8 hq
# [m_slots, inter] crosses 4 GiB; both occur at T >= 262,144 for MAGI-2 Base
# d=512, inter=2048, top_k=8, i.e. 20s and 30s), _hip_fp8_dn_mtile_kernel drops
# tt.pointer_range=32 (~3x slower DN). Keep y < 2 GiB and hq < 4 GiB via
# balanced token-slice chunking (0-ULP identical, 0 overhead <=10s).
_HIP_FP8_Y_MAX_BYTES = (1 << 31) - (32 << 20)
_HIP_FP8_HQ_MAX_BYTES = (1 << 32) - (64 << 20)


def _hip_fp8_chunk_tokens(n: int, top_k: int, inter: int, d: int = 512) -> int:
    """Return balanced per-chunk token count keeping ``y`` < 2 GiB and ``hq`` < 4 GiB, or ``n``."""
    if n <= 0 or top_k <= 0 or inter <= 0 or d <= 0:
        return max(n, 0)
    hq_bytes_per_token = top_k * inter
    y_bytes_per_token = top_k * d * 2
    max_tokens = min(
        _HIP_FP8_HQ_MAX_BYTES // hq_bytes_per_token,
        _HIP_FP8_Y_MAX_BYTES // y_bytes_per_token,
    )
    if max_tokens <= 0:
        raise ValueError(
            f"Single token FP8 MoE workspace (y={y_bytes_per_token} B, "
            f"hq={hq_bytes_per_token} B) exceeds chunk budget "
            f"(_HIP_FP8_Y_MAX_BYTES={_HIP_FP8_Y_MAX_BYTES} B, "
            f"_HIP_FP8_HQ_MAX_BYTES={_HIP_FP8_HQ_MAX_BYTES} B)"
        )
    if n <= max_tokens:
        return n
    n_chunks = (n + max_tokens - 1) // max_tokens
    return (n + n_chunks - 1) // n_chunks


def _hip_moe_fp8_ranked_core(
    tokens_src: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts_c: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_qc: torch.Tensor,
    w13_sc: torch.Tensor,
    w2_qc: torch.Tensor,
    w2_sc: torch.Tensor,
    alpha: float,
    limit: float,
    bm: int,
    out: torch.Tensor,
    *,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    own_start: int | None = None,
    id_offset: int = 0,
    prequant_xq: torch.Tensor | None = None,
    prequant_xs: torch.Tensor | None = None,
) -> None:
    n, d = tokens_src.shape
    top_k = topk_ids.shape[1]
    num_experts = counts_c.numel()
    inter = w13_qc.shape[1] // 2
    dev = tokens_src.device
    m_slots = n * top_k

    if (
        prequant_xq is not None
        and prequant_xs is not None
        and prequant_xq.shape == (n, d)
        and prequant_xq.dtype == torch.float8_e4m3fn
        and prequant_xs.numel() == n
        and prequant_xs.dtype == torch.float32
    ):
        xq = prequant_xq if prequant_xq.is_contiguous() else prequant_xq.contiguous()
        xs = prequant_xs.reshape(n).contiguous()
    else:
        xq = _hip_scratch(workspace, "hip_fp8_xq", (n, d), torch.float8_e4m3fn, dev)
        xs = _hip_scratch(workspace, "hip_fp8_xs", (n,), torch.float32, dev)
        _hip_quantize_rows_fp8_kernel[(n,)](
            tokens_src,
            xq,
            xs,
            tokens_src.stride(0),
            K=d,
            BLOCK_K=triton.next_power_of_2(d),
            num_warps=4,
        )

    avg_m = m_slots / max(num_experts, 1)
    h_bound = float(limit) * (float(limit) + 1.0)
    h_scale = h_bound / 448.0
    inv_h_scale = 448.0 / h_bound

    up_bk = 128 if d % 128 == 0 else 64
    use_up_sacc = inter >= 128 and inter % 128 == 0 and m_slots >= 4096 and avg_m > 32.0
    if use_up_sacc:
        up_bm = 128
        up_bnh = 128
        up_group_m = 16 if m_slots >= 524288 else 8
    else:
        up_bm = 64 if (m_slots < 4096 or avg_m <= 64.0) else bm
        up_bnh = 64
        up_group_m = 4

    dn_bk = 128 if inter % 128 == 0 else 64
    if d >= 256 and d % 256 == 0 and avg_m > 64.0 and m_slots * (d // 256) >= 65536:
        dn_bm, dn_bn, dn_warps, dn_group_m = 256, 256, 8, 16
        dn_nonkdim = 32
        dn_extra = {"waves_per_eu": 2}
    else:
        dn_bn = 128 if d >= 128 and d % 128 == 0 else 64
        dn_bm = 64 if (m_slots < 4096 or avg_m <= 64.0) else bm
        dn_warps, dn_group_m = 4, 4
        dn_nonkdim = 16
        dn_extra = {}

    up_tiles, up_max_tiles, dn_tiles, dn_max_tiles = _hip_build_order_and_mtiles(
        topk_ids,
        ranks,
        counts_c,
        up_bm,
        dn_bm,
        workspace=workspace,
        id_offset=id_offset,
    )

    hq = _hip_scratch(
        workspace, "hip_fp8_hq", (m_slots, inter), torch.float8_e4m3fn, dev
    )
    # Keep chunked FP8 y backing storage below 2 GiB (dedicated key + cap)
    # so unchunked MXFP4/BF16 runs sharing `workspace` never disable ROCm
    # Triton's tt.pointer_range=32 buffer instructions (+26 ms/layer cliff).
    y = _hip_scratch(
        workspace,
        "hip_fp8_down",
        (m_slots, d),
        torch.bfloat16,
        dev,
        max_storage_bytes=1 << 31,
    )
    int32_x = ((n - 1) * d + d) < (1 << 31)
    neg_alpha_log2e = -float(alpha) * 1.4426950408889634
    g_floor = -95.0 / max(abs(float(alpha)), 1e-6)

    up_kernel = (
        _hip_fp8_up_sacc_mtile_kernel if use_up_sacc else _hip_fp8_up_dual_mtile_kernel
    )
    up_extra = {"waves_per_eu": 2} if use_up_sacc else {}
    up_kernel[(up_max_tiles * (inter // up_bnh),)](
        xq,
        xs,
        w13_qc,
        w13_sc,
        *up_tiles,
        hq,
        neg_alpha_log2e,
        g_floor,
        float(limit),
        inv_h_scale,
        d // up_bk,
        D=d,
        INTER=inter,
        TOP_K=top_k,
        BM=up_bm,
        BNH=up_bnh,
        BK=up_bk,
        GROUP_M=up_group_m,
        INT32_X=int32_x,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        **up_extra,
    )

    _hip_fp8_dn_mtile_kernel[(dn_max_tiles * (d // dn_bn),)](
        hq,
        w2_qc,
        w2_sc,
        *dn_tiles,
        y,
        h_scale,
        inter // dn_bk,
        D=d,
        INTER=inter,
        BM=dn_bm,
        BN=dn_bn,
        BK=dn_bk,
        GROUP_M=dn_group_m,
        num_warps=dn_warps,
        num_stages=2,
        matrix_instr_nonkdim=dn_nonkdim,
        **dn_extra,
    )

    _hip_launch_combine(
        y,
        topk_weights,
        out,
        own_out=own_out,
        own_rank=own_rank,
        t_local=t_local,
        own_start=own_start,
    )


def magi2_moe_fp8_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    alpha: float,
    limit: float,
    bm: int = 128,
    *,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    id_offset: int = 0,
    w8a16_tail_start: int = 0,
    tail_start: int | None = None,
    tail_ranges: tuple[tuple[int, int], ...] | None = None,
    bf16_tail_w13: torch.Tensor | None = None,
    bf16_tail_w2: torch.Tensor | None = None,
    bf16_tail_round_gu: bool = True,
    prequant_xq: torch.Tensor | None = None,
    prequant_xs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native FP8 e4m3fn grouped MoE for ROCm gfx950 with zero-CPU-sync M-tile
    parallelism, 8-XCD swizzle, reusable workspace, direct-to-SDMA combine, and
    static-bound SwiGLU7 FP8 intermediate.

    Requires ``0 < limit <= 20`` for static scaling. The SwiGLU bound is
    ``|h| <= limit * (limit + 1)``
    (56.0 for SwiGLU7), so scaling ``h`` by ``448 / (limit * (limit + 1))``
    eliminates intermediate scale memory traffic and unlocks full ``BK = 128``
    hardware-accumulated FP8 MFMA across independent M-tiles (eliminating
    30x+ hot-expert serial CTA stragglers).

    ``w13_q`` / ``w13_s`` come from :func:`magi2_quantize_w13_fp8`;
    ``w2_q`` / ``w2_s`` come from :func:`magi2_quantize_w2_fp8`.
    """
    if not 0.0 < float(limit) <= 20.0:
        raise ValueError(
            f"magi2_moe_fp8_ranked requires 0 < limit <= 20 for static FP8 scaling, got {limit}"
        )
    tokens_src = tokens if tokens.stride(1) == 1 else tokens.contiguous()
    n, d = tokens_src.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    inter = w13_q.shape[1] // 2
    if d % 64 != 0 or inter % 64 != 0:
        raise ValueError(
            f"HIP FP8 MoE requires head_dim ({d}) % 64 == 0 and inter ({inter}) % 64 == 0"
        )
    own_lo, own_hi = _validate_moe_out_buffers(
        tokens_src, n, d, out, own_out, own_rank, t_local
    )
    dev = tokens_src.device
    m_slots = n * top_k
    if m_slots == 0:
        return _empty_moe_output(tokens_src, out, own_out)

    if out is None:
        out = torch.empty((n, d), dtype=tokens.dtype, device=dev)

    eff_tail = (
        tail_start
        if tail_start is not None
        else (w8a16_tail_start if w8a16_tail_start > 0 else None)
    )
    eff_ranges = _normalize_tail_ranges(n, eff_tail, tail_ranges)
    use_bf16_tail = bf16_tail_w13 is not None and bf16_tail_w2 is not None

    def _run_tail(start, end, fp8_weights=None):
        if use_bf16_tail:
            up, down = bf16_tail_w13, bf16_tail_w2
            scales = None
        else:
            up, up_s, down, down_s = fp8_weights or (
                w13_q.contiguous(),
                w13_s.contiguous(),
                w2_q.contiguous(),
                w2_s.contiguous(),
            )
            scales = (up_s, down_s)
        _hip_moe_bf16_tail(
            tokens_src,
            topk_ids,
            topk_weights,
            up,
            down,
            alpha,
            limit,
            num_experts,
            start,
            out,
            tail_end=end,
            weight_scales=scales,
            round_gu_bf16=bf16_tail_round_gu,
            workspace=workspace,
            own_out=own_out,
            own_rank=own_rank,
            t_local=t_local,
            id_offset=id_offset,
        )

    if eff_ranges == ((0, n),) and tokens_src.dtype == torch.bfloat16:
        _run_tail(0, n)
        return out
    if (
        eff_ranges
        and tokens_src.dtype == torch.bfloat16
        and (
            _tensors_may_overlap(tokens_src, out)
            or (own_out is not None and _tensors_may_overlap(tokens_src, own_out))
        )
    ):
        raise ValueError(
            "magi2_moe_fp8_ranked: in-place out/own_out aliasing tokens is "
            "unsupported with partial non-video bypass"
        )

    w13_qc = w13_q.contiguous()
    w13_sc = w13_s.contiguous()
    w2_qc = w2_q.contiguous()
    w2_sc = w2_s.contiguous()

    chunk_tokens = _hip_fp8_chunk_tokens(n, top_k, inter, d)
    if chunk_tokens < n:
        has_prequant = (
            prequant_xq is not None
            and prequant_xs is not None
            and prequant_xq.shape == (n, d)
            and prequant_xq.dtype == torch.float8_e4m3fn
            and prequant_xs.numel() == n
            and prequant_xs.dtype == torch.float32
        )
        pq_xq = (
            (prequant_xq if prequant_xq.is_contiguous() else prequant_xq.contiguous())
            if has_prequant
            else None
        )
        pq_xs = prequant_xs.reshape(n).contiguous() if has_prequant else None
        for st in range(0, n, chunk_tokens):
            en = min(st + chunk_tokens, n)
            ids_c = topk_ids[st:en]
            rk_c, cnt_c = _hip_compute_expert_ranks(
                ids_c,
                num_experts,
                id_offset=id_offset,
                workspace=workspace,
                key_prefix="hip_chunk",
            )
            chk_own_out, chk_own_start = _chunk_owned_rows(
                own_out, own_lo, own_hi, st, en
            )
            _hip_moe_fp8_ranked_core(
                tokens_src[st:en],
                ids_c,
                rk_c,
                cnt_c,
                topk_weights[st:en],
                w13_qc,
                w13_sc,
                w2_qc,
                w2_sc,
                alpha,
                limit,
                bm,
                out[st:en],
                workspace=workspace,
                own_out=chk_own_out,
                own_start=chk_own_start,
                id_offset=id_offset,
                prequant_xq=pq_xq[st:en] if pq_xq is not None else None,
                prequant_xs=pq_xs[st:en] if pq_xs is not None else None,
            )
    else:
        _hip_moe_fp8_ranked_core(
            tokens_src,
            topk_ids,
            ranks,
            counts.contiguous(),
            topk_weights,
            w13_qc,
            w13_sc,
            w2_qc,
            w2_sc,
            alpha,
            limit,
            bm,
            out,
            workspace=workspace,
            own_out=own_out,
            own_rank=own_rank,
            t_local=t_local,
            id_offset=id_offset,
            prequant_xq=prequant_xq,
            prequant_xs=prequant_xs,
        )

    if eff_ranges and tokens_src.dtype == torch.bfloat16:
        for lo, hi in eff_ranges:
            _run_tail(lo, hi, (w13_qc, w13_sc, w2_qc, w2_sc))
    return out


def _require_gfx950(device: torch.device, op_name: str) -> None:
    if not is_gfx950_device(device):
        arch = "non-HIP"
        if torch.version.hip is not None and device.type == "cuda":
            idx = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            arch = (
                getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "unknown")
                or "unknown"
            )
        raise RuntimeError(
            f"{op_name} requires ROCm CDNA4 (gfx950 / MI350X or MI355X), got {arch}"
        )
