# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 multi-head MoE grouped GEMMs on a block-aligned contiguous layout.

Scatter token rows into expert-sorted 128-row blocks, up GEMM with swiglu7 in
its epilogue, down GEMM, then a weighted fp32 combine. The GEMMs are persistent
with the tile and K loops flattened: K is only head_dim (256), so a tile has two
K steps and a one-tile-per-CTA grid cannot overlap loads with math.

Coverage: bf16 tokens and weights, head_dim a multiple of 64 and at most 256,
2 * intermediate a multiple of 256. The up GEMM runs as a Gluon ping-pong kernel
on sm90 and as a warp-specialized Triton kernel on sm100; other architectures
are not supported (``magi2_moe_ranked_supported``). Operands are bf16 with fp32
accumulation and swiglu7 on the fp32 accumulator; the sigmoid in swiglu7 is
evaluated as ``0.5 * tanh.approx(z / 2) + 0.5`` (one MUFU op), whose ~2^-11
error sits below the bf16 rounding of the intermediate activation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _combine_kernel(
    y_ptr, pos_ptr, w_ptr, out_ptr, D: tl.constexpr, TOP_K: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + row * TOP_K + k)
        acc += w * tl.load(y_ptr + p * D + d).to(tl.float32)
    tl.store(out_ptr + row * D + d, acc.to(out_ptr.dtype.element_ty))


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
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(
                ad.load([pm * BM, ki * BK]), wd.load([e * N2 + pn * BN, ki * BK]).T, acc
            )
        g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        if TANH:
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
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16]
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
            [4, 1],
            [232, 40],
        )


_GL_BN, _GL_BK, _GL_STAGES = 128, 64, 8


def _gluon_up_ok(a, w13, bm):
    k, n2 = a.shape[1], w13.shape[1]
    return (
        _HAS_GLUON
        and bm == 128
        and a.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(a.device)[0] == 9
        # A block resident: K // 64 tiles of 16 KB next to a 128 KB weight ring.
        and k % _GL_BK == 0
        and k <= 256
        and n2 % (2 * _GL_BN) == 0
    )


def _gluon_up(a, w13, blk_e, npp, h, alpha, limit, bm):
    k, n2 = a.shape[1], w13.shape[1]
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
        S=_GL_STAGES,
        num_warps=4,
    )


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
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d = tl.arange(0, D)
    x = tl.load(tok_ptr + r[:, None] * D + d[None, :], mask=rm[:, None])
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rk = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        dest = tl.load(off_ptr + e, mask=rm, other=0) + rk
        tl.store(
            a_ptr + dest.to(tl.int64)[:, None] * D + d[None, :], x, mask=rm[:, None]
        )
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        # Every block of an expert starts at a rank divisible by BM.
        tl.store(blk_e_ptr + dest // BM, e.to(tl.int32), mask=rm & (rk % BM == 0))


def _init_sms(dev):
    global _NUM_SMS
    triton.set_allocator(_alloc)
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(dev).multi_processor_count


_UNSUPPORTED_ARCH_MSG = (
    "magi2_moe_bf16_ranked runs on sm90 with Gluon or on sm100; "
    "check magi2_moe_ranked_supported first"
)


def magi2_moe_ranked_supported(
    device: torch.device, head_dim: int, intermediate_size: int
) -> bool:
    """Whether ``magi2_moe_bf16_ranked`` has an up GEMM for this device and shape:
    the Gluon kernel on sm90 or the warp-specialized kernel on sm100."""
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or torch.version.hip is not None
        or head_dim % 64
        or head_dim > 256
        or (2 * intermediate_size) % 256
    ):
        return False
    major = torch.cuda.get_device_capability(device)[0]
    return (major == 9 and _HAS_GLUON) or major == 10


def _grouped_experts(
    a,
    blk_e,
    npp,
    pos,
    topk_weights,
    w13,
    w2,
    n,
    out_dtype,
    alpha,
    limit,
    bm,
    dn_bn,
    dn_bk,
    dn_cfg,
):
    m_max, d = a.shape
    top_k = topk_weights.shape[1]
    n2, inter = w13.shape[1], w13.shape[1] // 2
    # The tile loops floor-divide with no masking: a remainder would leave h or y
    # partly unwritten.
    if n2 % 256 or d % 64 or inter % dn_bk or d % min(dn_bn, d):
        raise ValueError(
            f"MAGI-2 grouped GEMMs need 2*inter ({n2}) % 256, head_dim ({d}) % 64, "
            f"inter ({inter}) % {dn_bk} and head_dim % {min(dn_bn, d)} to be 0"
        )
    dev = a.device
    major = (
        torch.cuda.get_device_capability(dev)[0] if torch.version.hip is None else None
    )
    if major not in (9, 10) or (major == 9 and not _gluon_up_ok(a, w13, bm)):
        raise ValueError(_UNSUPPORTED_ARCH_MSG)
    h = torch.empty((m_max, inter), dtype=torch.bfloat16, device=dev)
    if major == 9:
        _gluon_up(a, w13.contiguous(), blk_e, npp, h, alpha, limit, bm)
        down, down_cfg = _down_bf16_kernel, dn_cfg
    else:
        # Tuned on B200 at the preview's shapes (4 warps; 4 and 3 stages).
        _up_swiglu_bf16_ws_kernel[(_NUM_SMS,)](
            a,
            w13,
            blk_e,
            npp,
            h,
            m_max,
            w13.shape[0] * n2,
            alpha,
            limit,
            NUM_SMS=_NUM_SMS,
            K=d,
            N2=n2,
            BM=bm,
            BN=256,
            BK=min(64, d),
            TANH=True,
            num_warps=4,
            num_stages=4,
        )
        down, down_cfg = _down_bf16_ws_kernel, (4, 3)
    y = torch.empty((m_max, d), dtype=torch.bfloat16, device=dev)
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
        BN=min(dn_bn, d),
        BK=dn_bk,
        num_warps=down_cfg[0],
        num_stages=down_cfg[1],
    )
    out = torch.empty((n, d), dtype=out_dtype, device=dev)
    _combine_kernel[(n,)](
        y, pos, topk_weights.float().contiguous(), out, D=d, TOP_K=top_k
    )
    return out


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
):
    """Routed experts for ids that ``magi2_route_tokens(..., with_ranks=True)``
    already histogrammed: one scan gives the block offsets and one scatter writes
    each token row to its slots, so no align, sort or gather kernel runs and any
    expert count works. ``tokens`` [T, D] bf16, ``topk_ids`` / ``ranks`` [T, k]
    int32, ``counts`` [E] int32, ``w13`` [E, 2I, D] with gate and up rows
    interleaved, ``w2`` [E, D, I]. Padding rows of the GEMM operands stay
    uninitialized; nothing reads their results."""
    if torch.version.hip is not None:
        raise ValueError(_UNSUPPORTED_ARCH_MSG)
    a, blk_e, npp, pos = _ranked_permute(tokens, topk_ids, ranks, counts, bm)
    return _grouped_experts(
        a,
        blk_e,
        npp,
        pos,
        topk_weights,
        w13,
        w2,
        tokens.shape[0],
        tokens.dtype,
        alpha,
        limit,
        bm,
        dn_bn,
        dn_bk,
        dn_cfg,
    )


def _ranked_permute(tokens, topk_ids, ranks, counts, bm):
    _init_sms(tokens.device)
    n, d = tokens.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    dev = tokens.device
    m_max = triton.cdiv(n * top_k + num_experts * (bm - 1), bm) * bm
    off = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    npp = torch.empty((1,), dtype=torch.int32, device=dev)
    _align_scan_kernel[(1,)](
        counts,
        off,
        npp,
        num_experts,
        BM=bm,
        BLOCK=triton.next_power_of_2(num_experts),
        num_warps=8,
    )
    a = torch.empty((m_max, d), dtype=torch.bfloat16, device=dev)
    pos = torch.empty((n * top_k,), dtype=torch.int32, device=dev)
    blk_e = torch.empty((m_max // bm,), dtype=torch.int32, device=dev)
    R = 16
    _scatter_bf16_kernel[(triton.cdiv(n, R),)](
        tokens.contiguous(),
        topk_ids,
        ranks,
        off,
        a,
        pos,
        blk_e,
        n,
        D=d,
        TOP_K=top_k,
        BM=bm,
        R=R,
        num_warps=4,
    )
    return a, blk_e, npp, pos
