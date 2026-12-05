"""TLX split-K main loop of the fused Muse Spark projections (gfx950), the TLX side of the
``SGLANG_USE_TLX_SPLITK_LOOP`` A/B (``splitk_tile.triton_splitk_partial`` is the Triton side; both give the same
bits).

One program's split-K partial of a ``BM x BN`` tile of ``X [M, K] @ W[N, K].T``: the A rows and the K-contiguous
``nn.Linear`` weight stream through ``NB`` padded, swizzled LDS buffers with direct-to-LDS buffer loads
(``tlx.buffer_load_to_local``) and async commit / wait groups, ``NB - 2`` groups in flight while the MFMA consumes the
oldest buffer (the pipeline of the vendored ``tlx.ops`` mm ``_row_major_direct_kernel``). The MFMA accumulates the K
tiles in order, so the partial has the bits of ``_dense_partial``'s ``tl.dot`` loop.

Weight streaming gains nothing from the LDS round trip, so this loop trails the Triton one; track the gap with
``test/manual/kernels/bench_muse_spark_fused_splitk.py``.
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.tlx_ops.kernels.mm.gfx950 import _wg_swizzled_offset_bases


def lds_bases(bm, bn, bk):
    """(A bases, B bases) of the padded LDS layouts, as hashable constexprs: A ``[BM, BK]`` and B ``[BK, BN]``, both
    K-contiguous."""

    def hashable(bases):
        return tuple(tuple(b) for b in bases)

    return hashable(_wg_swizzled_offset_bases((bm, bk), 1)), hashable(
        _wg_swizzled_offset_bases((bk, bn), 0)
    )


@triton.jit
def tlx_splitk_partial(
    X,
    W,
    rows,
    cols,
    k0,
    M: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    KT: tl.constexpr,
    NB: tl.constexpr,
    A_BASES: tl.constexpr,
    B_BASES: tl.constexpr,
    CACHE: tl.constexpr,
):
    """FP32 ``[BM, BN]`` partial over ``KT`` K tiles from ``k0``. Rows past ``M`` read a valid row (``rows % M``) and
    must not be stored. Launch with ``num_stages=1`` (the pipeline is explicit)."""
    tl.static_assert(KT >= NB and NB >= 3)
    a_local = tlx.local_alloc(
        (BM, BK),
        tlx.dtype_of(X),
        NB,
        layout=tlx.padded_shared_layout_encoding.with_bases(
            [(512, 16)], [list(b) for b in A_BASES], [BM, BK]
        ),
    )
    b_local = tlx.local_alloc(
        (BK, BN),
        tlx.dtype_of(W),
        NB,
        layout=tlx.padded_shared_layout_encoding.with_bases(
            [(512, 16)], [list(b) for b in B_BASES], [BK, BN]
        ),
    )
    rk = tl.arange(0, BK)
    a_off = (rows % M)[:, None] * K + k0 + rk[None, :]
    b_off = cols[None, :] * K + k0 + rk[:, None]
    for stage in tl.range(0, NB, loop_unroll_factor=NB):
        tlx.buffer_load_to_local(tlx.local_view(a_local, stage), X, a_off + stage * BK)
        tlx.buffer_load_to_local(
            tlx.local_view(b_local, stage), W, b_off + stage * BK, cache_modifier=CACHE
        )
        tlx.async_load_commit_group()
    tlx.async_load_wait_group(NB - 2)
    a = tlx.local_load(tlx.local_view(a_local, 0))
    b = tlx.local_load(tlx.local_view(b_local, 0))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in tl.range(0, KT - NB):
        nxt = (kt + 1) % NB
        refill = kt % NB
        refill_k = (kt + NB) * BK
        acc = tl.dot(a, b, acc)
        tlx.buffer_load_to_local(tlx.local_view(a_local, refill), X, a_off + refill_k)
        tlx.buffer_load_to_local(
            tlx.local_view(b_local, refill), W, b_off + refill_k, cache_modifier=CACHE
        )
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(NB - 2)
        a = tlx.local_load(tlx.local_view(a_local, nxt))
        b = tlx.local_load(tlx.local_view(b_local, nxt))
    acc = tl.dot(a, b, acc)
    tlx.async_load_wait_group(0)
    for tail in tl.range(0, NB - 1, loop_unroll_factor=NB - 1):
        stage = (KT - (NB - 1) + tail) % NB
        acc = tl.dot(
            tlx.local_load(tlx.local_view(a_local, stage)),
            tlx.local_load(tlx.local_view(b_local, stage)),
            acc,
        )
    return acc
