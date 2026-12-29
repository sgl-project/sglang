# SPDX-License-Identifier: Apache-2.0
"""Hopper sparse GQA over unscaled FP8 QSA cache slots."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _qsa_fp8(
    Q,
    K,
    V,
    Slots,
    Out,
    Lse,
    scale,
    KV_HEADS: gl.constexpr,
    GROUP: gl.constexpr,
    DIM: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK: gl.constexpr,
    WARPS: gl.constexpr,
    SPLITS: gl.constexpr,
    TILES: gl.constexpr,
):
    # Explicit MMA layouts keep both products in E4M3 on SM90. With only
    # 16 query heads per tile, tl.dot can promote both operands to FP16.
    mma: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [1, WARPS], [16, 8])
    lhs: gl.constexpr = gl.DotOperandLayout(0, mma, 4)
    rhs: gl.constexpr = gl.DotOperandLayout(1, mma, 4)
    tile: gl.constexpr = gl.BlockedLayout([1, 16], [2, 16], [WARPS, 1], [1, 0])
    row = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1)
    split = gl.program_id(2)
    i = gl.arange(0, 16, layout=gl.SliceLayout(1, tile))
    d = gl.arange(0, DIM, layout=gl.SliceLayout(0, tile))
    n = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, tile))
    q_head = (row * KV_HEADS + head) * GROUP + i
    q = gl.load(Q + q_head[:, None] * DIM + d[None, :], i[:, None] < GROUP, 0.0).to(
        gl.float32
    )
    # Round each query head's scale up to a power of two.
    amax = gl.max(gl.abs(q), 1)
    step = gl.exp2(gl.ceil(gl.log2(gl.maximum(amax / 448.0, 1e-12))))
    q8 = gl.convert_layout((q / step[:, None]).to(gl.float8e4nv), lhs)
    q_scale = gl.convert_layout(step, gl.SliceLayout(1, mma)) * (
        scale * 1.4426950408889634
    )
    maximum = gl.full([16], -float("inf"), gl.float32, layout=gl.SliceLayout(1, mma))
    denom = gl.full([16], 0.0, gl.float32, layout=gl.SliceLayout(1, mma))
    acc = gl.full([16, DIM], 0.0, gl.float32, layout=mma)
    for block in range(TILES):
        col = (split * TILES + block) * BLOCK + n
        slot = gl.load(Slots + row * TOPK + col, col < TOPK, -1)
        addr = (slot[:, None].to(gl.int64) * KV_HEADS + head) * DIM + d[None, :]
        k = gl.load(K + addr, slot[:, None] >= 0, 0.0)
        v = gl.load(V + addr, slot[:, None] >= 0, 0.0)
        kt = gl.convert_layout(gl.permute(k, (1, 0)), rhs)
        val = gl.convert_layout(v, rhs)
        score = (
            mma_v2(q8, kt, gl.full([16, BLOCK], 0.0, gl.float32, layout=mma))
            * q_scale[:, None]
        )
        valid = gl.convert_layout(slot >= 0, gl.SliceLayout(0, mma))
        score = gl.where(valid[None, :], score, -float("inf"))
        new_max = gl.maximum(maximum, gl.max(score, 1))
        safe = gl.where(new_max == -float("inf"), 0.0, new_max)
        p = gl.exp2(score - safe[:, None])
        alpha = gl.exp2(maximum - safe)
        denom = denom * alpha + gl.sum(p, 1)
        # Scale before rounding small probabilities to E4M3. Undo this
        # factor once at normalization, keeping the softmax sum in FP32.
        p8 = gl.convert_layout((p * 256.0).to(gl.float8e4nv), lhs)
        acc = mma_v2(p8, val, acc * alpha[:, None])
        maximum = new_max
    result = acc / gl.where(denom > 0, denom * 256.0, 1.0)[:, None]
    dst = q_head * SPLITS + split
    gl.store(
        Out + dst[:, None] * DIM + d[None, :],
        gl.convert_layout(result, tile),
        i[:, None] < GROUP,
    )
    if SPLITS > 1:
        lse = gl.where(denom > 0, maximum + gl.log2(denom), -float("inf"))
        gl.store(Lse + dst, gl.convert_layout(lse, gl.SliceLayout(1, tile)), i < GROUP)


def qsa_fp8_attention(q, k, v, slots, scale, *, num_splits=1):
    """Return BF16 attention or FP32 split partials for the QSA log2-LSE reducer."""
    rows, heads, dim = q.shape
    topk = slots.shape[1]
    assert (
        q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and slots.is_contiguous()
    )
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype == torch.float8_e4m3fn
    assert dim == 256 and k.shape == v.shape and k.shape[-1] == dim
    assert heads % k.shape[1] == 0 and heads // k.shape[1] <= 16
    if num_splits == 1:
        out = torch.empty_like(q)
        lse = None
    else:
        lse = torch.empty(
            (rows, heads, num_splits), device=q.device, dtype=torch.float32
        )
        out = torch.empty((*lse.shape, dim), device=q.device, dtype=torch.float32)
    block = 64
    warps = 2
    _qsa_fp8[(rows, k.shape[1], num_splits)](
        q,
        k,
        v,
        slots,
        out,
        lse,
        scale,
        k.shape[1],
        heads // k.shape[1],
        dim,
        topk,
        block,
        warps,
        num_splits,
        triton.cdiv(topk, block * num_splits),
        num_warps=warps,
        num_stages=2,
    )
    return out, lse
