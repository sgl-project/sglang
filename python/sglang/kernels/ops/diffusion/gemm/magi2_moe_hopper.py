# SPDX-License-Identifier: Apache-2.0
"""Hopper FP8 Up projection and SwiGLU7 for MAGI-2's 512-wide experts.

One producer loads a 128x512 activation tile shared by both consumers.
Two producers independently stream even and odd 128-column weight tiles.
Each consumer owns four K slices and two asynchronous output buffers.
The activation, weight and output buffers use 64 + 128 + 32 KiB per CTA.
"""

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


@gluon.jit
def _sigmoid(alpha, g):
    th = gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        [g * (alpha * 0.5)],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    return th * 0.5 + 0.5


@gluon.jit
def _load(
    ad,
    wd,
    blocks,
    used,
    a,
    b,
    a_ready,
    a_empty,
    b_ready,
    b_empty,
    SMS: gl.constexpr,
    PID: gl.constexpr,
):
    phase = 0
    for pm in range(gl.program_id(0), gl.load(used) // 128, SMS):
        # Both consumers release A after their final WGMMA. The activation
        # producer can start the next tile while the last epilogue runs.
        if PID == 2:
            mbarrier.wait(a_empty, phase ^ 1)
            mbarrier.expect(a_ready, 4 * ad.block_type.nbytes)
            for k in gl.static_range(4):
                tma.async_load(ad, [pm * 128, k * 128], a_ready, a.index(k))
        # There are 16 pairs per activation, so the weight barrier parity
        # resets on every trip through the outer loop.
        if PID < 2:
            e = gl.maximum(gl.load(blocks + pm), 0)
            for pair in range(16):
                for k in gl.static_range(4):
                    slot = PID * 4 + k
                    mbarrier.wait(b_empty.index(slot), (pair & 1) ^ 1)
                    mbarrier.expect(b_ready.index(slot), wd.block_type.nbytes)
                    tma.async_load(
                        wd,
                        [e * 4096 + (2 * pair + PID) * 128, k * 128],
                        b_ready.index(slot),
                        b.index(slot),
                    )
        phase ^= 1


@gluon.jit
def _consume(
    hd,
    a_scale,
    w_scale,
    blocks,
    used,
    a,
    b,
    h,
    a_ready,
    a_empty,
    b_ready,
    b_empty,
    alpha,
    limit,
    SMS: gl.constexpr,
    CID: gl.constexpr,
):
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, 128, 32]
    )
    rows = gl.arange(0, 128, gl.SliceLayout(1, mma))
    # Load four adjacent scales per lane. Expanding into the MMA layout
    # only after the K loop avoids keeping 32 scales live across WGMMA.
    packed: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [8, 1], [1, 0])
    cols = gl.arange(0, 128, gl.SliceLayout(0, packed))
    phase = 0
    for pm in range(gl.program_id(0), gl.load(used) // 128, SMS):
        e = gl.maximum(gl.load(blocks + pm), 0)
        sa = gl.load(a_scale + pm * 128 + rows)
        mbarrier.wait(a_ready, phase)
        for pair in range(16):
            pn = pair * 2 + CID
            sw = gl.load(w_scale + e * 4096 + pn * 128 + cols)
            acc = gl.zeros([128, 128], gl.float32, mma)
            for k in gl.static_range(4):
                slot = CID * 4 + k
                mbarrier.wait(b_ready.index(slot), pair & 1)
                acc = warpgroup_mma(
                    a.index(k), b.index(slot).permute((1, 0)), acc, is_async=True
                )
            for k in gl.static_range(4):
                acc = warpgroup_mma_wait(3 - k, deps=[acc])
                mbarrier.arrive(b_empty.index(CID * 4 + k))
            if pair == 15:
                mbarrier.arrive(a_empty)
            expanded = gl.convert_layout(sw, gl.SliceLayout(0, mma))
            acc = acc * (sa[:, None] * expanded[None, :])
            g, u = gl.split(gl.reshape(acc, [128, 64, 2]))
            g = gl.minimum(g, limit)
            u = gl.minimum(gl.maximum(u, -limit), limit)
            hv = g * _sigmoid(alpha, g) * (u + 1.0)
            hq = (hv * 8.0).to(gl.float8e4nv)
            # Only the intervening store may still be in flight when this
            # consumer reuses its own buffer. Drain both before CTA exit.
            epi = h.index(CID * 2 + (pair & 1))
            tma.store_wait(1)
            epi.store(hq)
            fence_async_shared()
            tma.async_store(hd, [pm * 128, pn * 64], epi)
        phase ^= 1
    tma.store_wait(0)


@gluon.jit
def _up(
    ad,
    wd,
    hd,
    sa,
    sw,
    blocks,
    used,
    alpha,
    limit,
    SMS: gl.constexpr,
):
    a = gl.allocate_shared_memory(gl.float8e4nv, [4, 128, 128], ad.layout)
    b = gl.allocate_shared_memory(gl.float8e4nv, [8, 128, 128], wd.layout)
    h = gl.allocate_shared_memory(gl.float8e4nv, [4, 128, 64], hd.layout)
    a_ready = mbarrier.allocate_mbarrier()
    a_empty = mbarrier.allocate_mbarrier()
    b_ready = mbarrier.allocate_mbarrier(batch=8)
    b_empty = mbarrier.allocate_mbarrier(batch=8)
    mbarrier.init(a_ready, count=1)
    mbarrier.init(a_empty, count=2)
    for i in gl.static_range(8):
        mbarrier.init(b_ready.index(i), count=1)
        mbarrier.init(b_empty.index(i), count=1)
    gl.warp_specialize(
        [
            (
                _consume,
                (
                    hd,
                    sa,
                    sw,
                    blocks,
                    used,
                    a,
                    b,
                    h,
                    a_ready,
                    a_empty,
                    b_ready,
                    b_empty,
                    alpha,
                    limit,
                    SMS,
                    0,
                ),
            ),
            (
                _consume,
                (
                    hd,
                    sa,
                    sw,
                    blocks,
                    used,
                    a,
                    b,
                    h,
                    a_ready,
                    a_empty,
                    b_ready,
                    b_empty,
                    alpha,
                    limit,
                    SMS,
                    1,
                ),
            ),
            (
                _load,
                (
                    ad,
                    wd,
                    blocks,
                    used,
                    a,
                    b,
                    a_ready,
                    a_empty,
                    b_ready,
                    b_empty,
                    SMS,
                    0,
                ),
            ),
            (
                _load,
                (
                    ad,
                    wd,
                    blocks,
                    used,
                    a,
                    b,
                    a_ready,
                    a_empty,
                    b_ready,
                    b_empty,
                    SMS,
                    1,
                ),
            ),
            (
                _load,
                (
                    ad,
                    wd,
                    blocks,
                    used,
                    a,
                    b,
                    a_ready,
                    a_empty,
                    b_ready,
                    b_empty,
                    SMS,
                    2,
                ),
            ),
        ],
        [8, 1, 1, 1],
        [112, 40, 40, 40],
    )


def _desc(t, shape):
    return TensorDescriptor.from_tensor(
        t, shape, gl.NVMMASharedLayout.get_default_for(shape, gl.float8e4nv)
    )


def up(q, sa, w, sw, blocks, used, out, sms):
    """Write activated FP8 rows for the block-aligned prefix specified by used."""
    m = q.shape[0]
    if (
        m % 128
        or q.shape[1:] != (512,)
        or w.shape[1:] != (4096, 512)
        or sw.shape != w.shape[:2]
        or out.shape[0] < m
        or out.shape[1:] != (2048,)
    ):
        raise ValueError("Expected MAGI-2 FP8 Up with M%128=0, K=512 and N=4096")
    return _up[(sms,)](
        _desc(q, [128, 128]),
        _desc(w.view(-1, 512), [128, 128]),
        _desc(out[:m], [128, 64]),
        sa,
        sw.view(-1),
        blocks,
        used,
        1.702,
        7.0,
        SMS=sms,
        num_warps=8,
    )
