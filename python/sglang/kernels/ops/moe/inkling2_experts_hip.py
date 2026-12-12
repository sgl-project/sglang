"""NVFP4, MXFP8 and UINT4-AWQ expert GEMMs on ROCm, on rows in source (token, top-k)
order.

Like the Hopper path, activations arrive fake-quantized to their exact NVFP4 / MXFP8
values and the weights are dequantized in the main loop, so every product matches the
block-scaled MMA exactly; only the FP32 accumulation order differs. NVFP4 values
without the outer scale lie in [2^-10, 2688], exact in FP16, so on gfx950 the NVFP4
GEMM runs FP16 MMA on natively converted weights; MXFP8 weights convert to BF16 with
their UE8M0 scale in one step. UINT4-AWQ weights (W4A16, in the checkpoint's AutoAWQ
layout) decode to BF16 and run a BF16 MMA on BF16 activations. The GEMM reads the rows
routed to this rank's experts through dst2src and writes each result back to its
source row."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.inkling2_experts_sm90 import _ue8m0
from sglang.kernels.ops.moe.inkling2_moe import _capped_swiglu
from sglang.kernels.ops.moe.inkling2_route import ROUTE_MAX_IDS, route_metadata
from sglang.kernels.ops.moe.inkling_moe import (
    compute_expert_block_metadata,
    compute_grouped_gemm_metadata,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.utils import is_hip

UINT4_GROUP = 128  # UINT4-AWQ scale group along K
_GROUP = tl.constexpr(UINT4_GROUP)  # globals read by a Triton kernel must be constexprs


@triton.jit
def _nvfp4_weight_tile(
    W,
    WS,
    expert,
    cols,
    col_mask,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """(BN, BK) BF16 tile of e2m1 values times their e4m3 block-16 scales."""
    rows = expert * N + cols
    packed_cols = k0 // 2 + tl.arange(0, BK // 2)
    p = tl.load(
        W + rows[:, None] * (K // 2) + packed_cols[None, :],
        col_mask[:, None],
        other=0,
    ).to(tl.int16)
    nibbles = tl.reshape(tl.join(p & 0xF, (p >> 4) & 0xF), (BN, BK))
    # e2m1 bits placed in an fp16 so that value * 2^14 is the e2m1 value.
    bits = ((nibbles & 8) << 12) | ((nibbles & 7) << 9)
    values = bits.to(tl.float16, bitcast=True) * 16384.0
    scale_cols = k0 // 16 + tl.arange(0, BK // 16)
    scales = tl.load(
        WS + rows[:, None] * (K // 16) + scale_cols[None, :], col_mask[:, None]
    ).to(tl.float16)
    # Exact in FP16 like _nvfp4_native_tile. In FP32 the scale broadcast became
    # v_pk_mul_f32 reading the scale pair through op_sel, which on gfx950 sometimes
    # zeroes the low result in lanes 48-63 (seen at BN = BK = 128).
    w = tl.reshape(values, (BN, BK // 16, 16)) * scales[:, :, None]
    return tl.reshape(w, (BN, BK)).to(tl.bfloat16)


@triton.jit
def _mxfp8_weight_tile(
    W,
    WS,
    expert,
    cols,
    col_mask,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """(BN, BK) BF16 tile of e4m3 values times their ue8m0 block-32 scales."""
    rows = expert * N + cols
    k = k0 + tl.arange(0, BK)
    w = tl.load(W + rows[:, None] * K + k[None, :], col_mask[:, None]).to(tl.float32)
    scale_cols = k0 // 32 + tl.arange(0, BK // 32)
    exponent = tl.load(
        WS + rows[:, None] * (K // 32) + scale_cols[None, :],
        col_mask[:, None],
        other=127,
    )
    w = tl.reshape(w, (BN, BK // 32, 32)) * _ue8m0(exponent)[:, :, None]
    return tl.reshape(w, (BN, BK)).to(tl.bfloat16)


# v_cvt_scalef32_pk_* exist from gfx950 (CDNA4) on.
NATIVE_CVT = tl.constexpr(
    is_hip()
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties().gcnArchName.startswith("gfx95")
)
if NATIVE_CVT:
    try:
        from sglang.kernels.ops.moe import inkling2_experts_gluon as experts_gluon
    except ImportError:  # Triton without Gluon's CDNA4 ops
        experts_gluon = None
else:
    experts_gluon = None
# Whether experts can take the MFMA order of experts_gluon (mfma_order_*).
MFMA_ORDER = experts_gluon is not None


@triton.jit
def _cvt_pairs(pairs, scale, OP: tl.constexpr, DTYPE: tl.constexpr):
    """`OP dst, pairs, scale` on each lane: two values packed in dst -> (low, high)."""
    packed = tl.inline_asm_elementwise(
        OP + " $0, $1, $2",
        "=v,v,v",
        [pairs, scale],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    low = (packed & 0xFFFF).to(tl.int16).to(DTYPE, bitcast=True)
    high = (packed >> 16).to(tl.int16).to(DTYPE, bitcast=True)
    return low, high


@triton.jit
def _nvfp4_native_tile(
    W,
    WS,
    expert,
    cols,
    col_mask,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """_nvfp4_weight_tile in FP16 through v_cvt_scalef32_pk_f16_fp4 (unit scale)."""
    rows = expert * N + cols
    packed_cols = k0 // 2 + tl.arange(0, BK // 2)
    p = tl.load(
        W + rows[:, None] * (K // 2) + packed_cols[None, :],
        col_mask[:, None],
        other=0,
    ).to(tl.int32)
    low, high = _cvt_pairs(
        p, tl.full(p.shape, 1.0, tl.float32), "v_cvt_scalef32_pk_f16_fp4", tl.float16
    )
    values = tl.reshape(tl.join(low, high), (BN, BK // 16, 16))
    scale_cols = k0 // 16 + tl.arange(0, BK // 16)
    scales = tl.load(
        WS + rows[:, None] * (K // 16) + scale_cols[None, :], col_mask[:, None]
    ).to(tl.float16)
    return tl.reshape(values * scales[:, :, None], (BN, BK))


@triton.jit
def _mfma_order_units(
    W, expert, k0, N, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    """The (BN, BK // 2) 2-value units (NVFP4 bytes, MXFP8 16-bit pairs) of a tile
    in experts_gluon's MFMA order, loaded in storage order and permuted."""
    tl.static_assert(BK <= 256)
    # [16-row group][K // 128][lane group][row][32-K block][4 units]
    groups = tl.program_id(1) * (BN // 16) + tl.arange(0, BN // 16)
    halves: tl.constexpr = max(BK // 256, 1)
    run: tl.constexpr = min(BK // 8, 16)
    offsets = (
        (groups * 16)[:, None, None, None, None] * (K // 2)
        + (k0 // 128 + tl.arange(0, halves))[None, :, None, None, None] * 1024
        + tl.arange(0, 4)[None, None, :, None, None] * 256
        + tl.arange(0, 16)[None, None, None, :, None] * 16
        + (k0 % 128 // 32 * 4 + tl.arange(0, run))[None, None, None, None, :]
    )
    units = tl.load(W + expert * N * (K // 2) + offsets)
    units = tl.reshape(units, (BN // 16, halves, 4, 16, run // 4, 4))
    return tl.reshape(tl.permute(units, (0, 3, 1, 4, 2, 5)), (BN, BK // 2))


@triton.jit
def _nvfp4_mfma_order_tile(
    W,
    WS,
    expert,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """_nvfp4_native_tile on weights and scales in MFMA order."""
    p = _mfma_order_units(W, expert, k0, N, K, BN, BK).to(tl.int32)
    low, high = _cvt_pairs(
        p, tl.full(p.shape, 1.0, tl.float32), "v_cvt_scalef32_pk_f16_fp4", tl.float16
    )
    values = tl.reshape(tl.join(low, high), (BN, BK // 16, 16))
    # Scales: [16-row group][K // 256][16-K half][row][32-K block].
    groups = tl.program_id(1) * (BN // 16) + tl.arange(0, BN // 16)
    blocks: tl.constexpr = min(BK // 32, 8)
    s_offsets = (
        groups[:, None, None, None] * K
        + tl.arange(0, 2)[None, :, None, None] * 128
        + tl.arange(0, 16)[None, None, :, None] * 8
        + (k0 // 256 * 256 + k0 % 256 // 32 + tl.arange(0, blocks))[None, None, None, :]
    )
    scales = tl.load(WS + expert * N * (K // 16) + s_offsets)
    scales = tl.reshape(tl.permute(scales, (0, 2, 3, 1)), (BN, BK // 16)).to(tl.float16)
    return tl.reshape(values * scales[:, :, None], (BN, BK))


@triton.jit
def _mxfp8_mfma_order_tile(
    W,
    WS,
    expert,
    cols,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """_mxfp8_native_tile on weights in MFMA order (the scales keep their layout)."""
    pairs = _mfma_order_units(W.to(tl.pointer_type(tl.int16)), expert, k0, N, K, BN, BK)
    pairs = pairs.to(tl.int32) & 0xFFFF
    rows = expert * N + cols
    scale_cols = k0 // 32 + tl.arange(0, BK // 32)
    exponent = tl.load(WS + rows[:, None] * (K // 32) + scale_cols[None, :])
    scale = tl.broadcast_to(_ue8m0(exponent)[:, :, None], (BN, BK // 32, 16))
    low, high = _cvt_pairs(
        pairs,
        tl.reshape(scale, (BN, BK // 2)),
        "v_cvt_scalef32_pk_bf16_fp8",
        tl.bfloat16,
    )
    return tl.reshape(tl.join(low, high), (BN, BK))


@triton.jit
def _mxfp8_native_tile(
    W,
    WS,
    expert,
    cols,
    col_mask,
    k0,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """_mxfp8_weight_tile through v_cvt_scalef32_pk_bf16_fp8, which applies the
    exponent of its FP32 scale: exactly the UE8M0 scale."""
    rows = expert * N + cols
    pair_cols = k0 // 2 + tl.arange(0, BK // 2)
    pairs = (
        tl.load(
            W.to(tl.pointer_type(tl.int16))
            + rows[:, None] * (K // 2)
            + pair_cols[None, :],
            col_mask[:, None],
            other=0,
        ).to(tl.int32)
        & 0xFFFF
    )
    scale_cols = k0 // 32 + tl.arange(0, BK // 32)
    exponent = tl.load(
        WS + rows[:, None] * (K // 32) + scale_cols[None, :],
        col_mask[:, None],
        other=127,
    )
    scale = tl.broadcast_to(_ue8m0(exponent)[:, :, None], (BN, BK // 32, 16))
    low, high = _cvt_pairs(
        pairs,
        tl.reshape(scale, (BN, BK // 2)),
        "v_cvt_scalef32_pk_bf16_fp8",
        tl.bfloat16,
    )
    return tl.reshape(tl.join(low, high), (BN, BK))


@triton.jit
def _unpack_n8_interleaved(w):
    """int32 (R, C) AutoAWQ words -> int32 (R, 8 * C) 4-bit values in column order.
    Column c sits at bit 16 * (c % 2) + 4 * (c // 2). tl.join appends a minor
    dimension, so this nesting flattens to c0, c1, ..., c7. (A 3-D shift table
    gives the same bits but a 1.2-1.8x slower expert GEMM at decode sizes.)"""
    c0 = w & 0xF
    c1 = (w >> 16) & 0xF
    c2 = (w >> 4) & 0xF
    c3 = (w >> 20) & 0xF
    c4 = (w >> 8) & 0xF
    c5 = (w >> 24) & 0xF
    c6 = (w >> 12) & 0xF
    c7 = (w >> 28) & 0xF
    t = tl.join(
        tl.join(tl.join(c0, c4), tl.join(c2, c6)),
        tl.join(tl.join(c1, c5), tl.join(c3, c7)),
    )
    return tl.reshape(t, (w.shape[0], w.shape[1] * 8))


@triton.jit
def _uint4_npacked_weight_tile(
    W,
    WS,
    WZ,
    expert,
    k0,
    n0,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """(BK, BN) BF16 tile of (q - zp) * scale, computed in FP32 and rounded once.
    W is int32 [E, K, N/8] words, WS [E, K/128, N] scales, WZ int32 [E, K/128, N/8]
    zero points. The K tile lies inside one 128-wide scale group."""
    g = k0 // _GROUP
    krows = expert * K + k0 + tl.arange(0, BK)
    ncols = n0 + tl.arange(0, BN)
    wcols = n0 // 8 + tl.arange(0, BN // 8)
    sc = tl.load(WS + (expert * (K // _GROUP) + g) * N + ncols)
    zrow = WZ + (expert * (K // _GROUP) + g) * (N // 8)
    words = tl.load(W + krows[:, None] * (N // 8) + wcols[None, :])
    q = _unpack_n8_interleaved(words)
    zp = _unpack_n8_interleaved(tl.load(zrow + wcols)[None, :])
    return ((q - zp).to(tl.float32) * sc[None, :]).to(tl.bfloat16)


@triton.jit
def _grouped_dequant_gemm(
    X,
    W,
    WS,
    Y,
    Offsets,
    Dst2Src,
    Schedule,
    rows,
    N,
    K: tl.constexpr,
    GATHER_DIV: tl.constexpr,
    NVFP4: tl.constexpr,
    MFMA_ORDER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_SPLIT: tl.constexpr,
    WZ=None,
    UINT4_N: tl.constexpr = 0,
):
    entry = tl.load(Schedule + tl.program_id(0))
    if entry == -1:
        return
    expert = (entry & 0xFFFF).to(tl.int64)
    block = entry >> 16
    lo = tl.load(Offsets + expert)
    hi = tl.load(Offsets + expert + 1)
    positions = lo + block * BM + tl.arange(0, BM)
    row_mask = positions < hi
    src = tl.load(Dst2Src + positions, row_mask, other=0).to(tl.int64)
    x_rows = src // GATHER_DIV
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    col_mask = cols < N
    split = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(split * K_SPLIT, (split + 1) * K_SPLIT, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + x_rows[:, None] * K + k[None, :], row_mask[:, None], other=0)
        if WZ is not None:
            w = _uint4_npacked_weight_tile(
                W, WS, WZ, expert, k0, tl.program_id(1) * BN, UINT4_N, K, BN, BK
            )
        elif NVFP4 and MFMA_ORDER:
            w = _nvfp4_mfma_order_tile(W, WS, expert, k0, N, K, BN, BK)
        elif MFMA_ORDER:
            w = _mxfp8_mfma_order_tile(W, WS, expert, cols, k0, N, K, BN, BK)
        elif NVFP4 and NATIVE_CVT:
            w = _nvfp4_native_tile(W, WS, expert, cols, col_mask, k0, N, K, BN, BK)
        elif NVFP4:
            w = _nvfp4_weight_tile(W, WS, expert, cols, col_mask, k0, N, K, BN, BK)
        elif NATIVE_CVT:
            w = _mxfp8_native_tile(W, WS, expert, cols, col_mask, k0, N, K, BN, BK)
        else:
            w = _mxfp8_weight_tile(W, WS, expert, cols, col_mask, k0, N, K, BN, BK)
        w = w.to(x.dtype)
        if WZ is not None:  # the tile is (BK, BN), the others (BN, BK)
            acc = tl.dot(x, w, acc)
        else:
            acc = tl.dot(x, tl.trans(w), acc)
    # With a split K the partials go to slab `split` of Y, reduced in split order.
    tl.store(
        Y + (split * rows + src[:, None]) * N + cols[None, :],
        acc.to(Y.dtype.element_ty),
        row_mask[:, None] & col_mask[None, :],
    )


class GemmConfig(NamedTuple):
    bm: int
    bn: int
    bk: int
    split_k: int
    warps: int
    stages: int


def default_config(rows, num_experts, nvfp4=False, mfma_order=False):
    """Tiles from MI350X sweeps (EP8, 48 of 384 experts local): decode is
    weight-bandwidth bound and splits K while few experts are active. 16-row tiles on
    MFMA-order weights run experts_gluon, whose width is fixed. mfma_order: weights in
    experts_gluon's MFMA order, which take other prefill tiles with the same K split
    (bitwise)."""
    if is_batch_invariant_mode_enabled():
        # one tile and K order for every batch
        return GemmConfig(16, 64, 256, 1, 4, 1)
    # MTP verify at c1 is 64 rows (8 draft tokens x top-8); above 64 rows the
    # consumers' reads of the FP32 partials cost more than splitting K saves
    if rows <= 64:
        return GemmConfig(16, 64, 256, 6, 4, 1)
    if rows <= 256:
        return GemmConfig(16, 64, 256, 1, 4, 1)
    if rows <= 1024:
        return GemmConfig(16, 64, 256, 2, 4, 1)
    rows_per_expert = triton.cdiv(rows, num_experts)
    if rows_per_expert <= 32:
        # MTP verify above c16, decode above c128
        return GemmConfig(16, 64, 256, 1, 4, 1)
    # MFMA-order prefill tiles are timed on a real 8k-token prefill's routing (rows per
    # expert up to 25x the mean); uniform routing picks slower tiles here
    if mfma_order and (rows_per_expert > 64 or not nvfp4):
        return GemmConfig(64, 256, 128, 1, 8, 1)
    if rows_per_expert <= 64:
        if mfma_order:
            return GemmConfig(64, 128, 128, 1, 4, 1)
        return GemmConfig(64, 128, 64, 1, 8, 2)
    # swept on MI350X at 8192 tokens (~170 rows per expert)
    return GemmConfig(128, 128, 128, 1, 4, 1)


# UINT4-AWQ (max rows per 128 experts, config) from MI355X sweeps with the real weights,
# rows = tokens x top-8 over all experts; BK divides the 128-wide scale group. Both
# GEMMs of a layer share one routing schedule, so BM depends on the row count only.
_UINT4_TABLE = [
    (256, GemmConfig(16, 128, 64, 9, 2, 2)),
    (1024, GemmConfig(16, 128, 128, 3, 2, 2)),
    (2048, GemmConfig(32, 128, 64, 1, 2, 2)),
    (4096, GemmConfig(64, 128, 128, 1, 4, 2)),
    (None, GemmConfig(128, 128, 64, 1, 8, 2)),  # the 4-warp config is 30-40 % slower
]


def uint4_config(rows, num_experts):
    if is_batch_invariant_mode_enabled():
        # one tile and one K order (no split) for every batch; BK 64 divides both K
        # widths (2304, 1152) and the 128-wide scale group
        return GemmConfig(16, 128, 64, 1, 2, 2)
    for max_rows, cfg in _UINT4_TABLE:
        if max_rows is None or rows <= max_rows * num_experts // 128:
            return cfg


def activation_dtype(weight_dtype):
    """The dtype expert_gemm takes the fake-quantized activations in."""
    return (
        torch.float16 if weight_dtype == torch.uint8 and NATIVE_CVT else torch.bfloat16
    )


class Route(NamedTuple):
    dst2src: torch.Tensor  # sorted position -> source (token, top-k) row
    counts: torch.Tensor  # rows of each local expert
    offsets: torch.Tensor  # absolute sorted positions of the local experts' rows
    block_m: int | None  # the block height of schedule, if routing built one
    schedule: torch.Tensor | None


def route(ids, start, num_local, num_experts, weights=None, *, block_m=None):
    """Sort the flattened routed ids by expert for this rank's experts
    [start, start + num_local). Up to ROUTE_MAX_IDS ids sort in one launch that also
    builds the block_m schedule."""
    flat = ids.flatten()
    if block_m is not None and flat.numel() <= ROUTE_MAX_IDS:
        if weights is None:
            weights = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
        _, dst2src, _, counts, offsets, _, schedule, _ = route_metadata(
            flat, weights.flatten(), start, num_local, num_experts, block_size_m=block_m
        )
        return Route(dst2src, counts, offsets, block_m, schedule)
    sorted_ids, dst2src = torch.sort(flat.to(torch.int16), stable=True)
    counts, offsets, _, _ = compute_grouped_gemm_metadata(
        sorted_ids, num_experts, block_size_m=128
    )
    counts = counts[start : start + num_local]
    offsets = offsets[start : start + num_local + 1]
    return Route(dst2src.to(torch.int32), counts, offsets, None, None)


def expert_gemm(
    x,
    weight,
    scales,
    route_info,
    out_size,
    gather_div,
    out_dtype,
    rows,
    *,
    num_experts,
    config=None,
    mfma_order=False,
    zero_point=None,
):
    """Row r (source order, routed to a local expert) of the result is
    x[r // gather_div] times that expert's dequantized weights; other rows are unset.
    NVFP4 weights are (experts, n, k // 2) uint8 with (experts, n, k // 16) e4m3
    scales; MXFP8 weights are (experts, n, k) e4m3 with (experts, n, k // 32) ue8m0
    scales. The NVFP4 outer scales are left to the consumer. rows counts every routed
    row over num_experts global experts. Returns the split-K partials as (splits,
    rows, out_size) FP32 (one split: the result itself, unsqueezed), which the
    consumer sums in split order.
    mfma_order: weights and scales in experts_gluon's MFMA order; 16-row tiles then
    run the Gluon kernel, which is bitwise the Triton one.
    zero_point: UINT4-AWQ weights in checkpoint layout (int32 words, FP32 scales, int32
    zero points); the tile is (q - zp) * scale rounded once to BF16, activations BF16."""
    dst2src, counts, offsets = route_info.dst2src, route_info.counts, route_info.offsets
    uint4 = zero_point is not None
    nvfp4 = weight.dtype == torch.uint8
    assert x.dtype == activation_dtype(weight.dtype), x.dtype
    assert not mfma_order or MFMA_ORDER
    num_local = weight.shape[0]
    width = x.shape[1]
    out = torch.empty((rows, out_size), dtype=out_dtype, device=x.device)
    if not rows:
        return out.unsqueeze(0)
    if uint4:
        cfg = config or uint4_config(rows, num_experts)
    else:
        cfg = config or default_config(rows, num_experts, nvfp4, mfma_order)
    if config is None:
        # Inkling-2-Mini's w2 is 1152 wide (9 x 128): halve BK until it divides K
        while width % cfg.bk and cfg.bk > 64:
            cfg = cfg._replace(bk=cfg.bk // 2)
    assert width % cfg.bk == 0 and out_size % cfg.bn == 0
    # The largest split of at most cfg.split_k that divides the K tiles evenly.
    tiles = width // cfg.bk
    split_k = max(s for s in range(1, cfg.split_k + 1) if tiles % s == 0)
    cfg = cfg._replace(split_k=split_k)
    k_split = width // split_k
    if route_info.block_m == cfg.bm:
        schedule = route_info.schedule
    else:
        _, schedule = compute_expert_block_metadata(counts, rows, block_size_m=cfg.bm)
    partials = (
        out
        if cfg.split_k == 1
        else torch.empty(
            (cfg.split_k, rows, out_size), dtype=torch.float32, device=x.device
        )
    )
    # Valid schedule entries come first; at most one partial block per active expert.
    blocks = min(schedule.numel(), triton.cdiv(rows, cfg.bm) + min(num_local, rows))
    if mfma_order and (cfg.bm, cfg.bk) == (experts_gluon.BM, experts_gluon.BK):
        # BN is free: the result depends only on the K split.
        experts_gluon.grouped_gemm(
            x,
            weight,
            scales,
            partials,
            route_info._replace(schedule=schedule),
            rows,
            gather_div,
            cfg.split_k,
            blocks,
        )
    else:
        _grouped_dequant_gemm[(blocks, triton.cdiv(out_size, cfg.bn), cfg.split_k)](
            x,
            weight,
            scales,
            partials,
            offsets,
            dst2src,
            schedule,
            rows,
            out_size,
            width,
            gather_div,
            nvfp4,
            mfma_order,
            cfg.bm,
            cfg.bn,
            cfg.bk,
            k_split,
            zero_point,
            out_size if uint4 else 0,
            num_warps=cfg.warps,
            num_stages=cfg.stages,
        )
    return partials if cfg.split_k > 1 else out.unsqueeze(0)


@triton.jit
def _swiglu_bf16(
    X,
    Ids,
    Gammas,
    Y,
    start,
    num_local,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    offs = row * 2 * N + 2 * cols
    gate = tl.load(X + offs, mask, other=0)
    up = tl.load(X + offs + 1, mask, other=0)
    if SPLITS > 1:  # split-K partials: their sum in split order, as a BF16 reduce
        for split in tl.static_range(1, SPLITS):
            gate += tl.load(X + split * split_stride + offs, mask, other=0)
            up += tl.load(X + split * split_stride + offs + 1, mask, other=0)
        gate, up = gate.to(tl.bfloat16), up.to(tl.bfloat16)
    gate, up = gate.to(tl.float32), up.to(tl.float32)
    y = _capped_swiglu(gate, up, tl.load(Gammas + row), GATE_CAP, UP_CAP)
    tl.store(Y + row * N + cols, y.to(tl.bfloat16), mask)


def swiglu_bf16(acc, ids, gammas, start, num_local, caps, block=256):
    """BF16 capped SwiGLU times the route weight of expert_gemm's w13 result
    (interleaved gate/up rows in source order; split-K partials are summed in split
    order and rounded to BF16 first). Rows not routed to this rank are left unset."""
    splits = acc.shape[0]
    rows, width = acc.shape[1], acc.shape[2] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    if rows:
        _swiglu_bf16[(rows, triton.cdiv(width, block))](
            acc,
            ids,
            gammas,
            y,
            start,
            num_local,
            width,
            block,
            *caps,
            split_stride=acc[0].numel() if splits > 1 else 0,
            SPLITS=splits,
            enable_fp_fusion=False,
        )
    return y
