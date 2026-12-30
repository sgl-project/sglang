"""The routed experts of a Quark MXFP4 W4A16 MoE layer on gfx942 for every batch size,
from one copy of the weights in AITER's preshuffled layout.

Batches run in AITER's BF16 x MXFP4 grouped GEMMs (``moe_2stage_a16wmix``); the few
rows of a small decode step run in ``w4a16_small_batch``, which reads the same layout.
The GEMMs take intermediate columns in multiples of 128, so a rank's columns are
padded with zero weights: 160 to 256 at TP4 (1.6x the expert weights, about 9 GB more
a rank for Qwen3.8-Flash-Next) and 320 to 384 at TP2 (1.2x, about 7 GB). The
small-batch kernel skips the padding.
"""

import functools
import importlib.util
from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

__all__ = ["W4a16GroupedExperts", "prepare", "w4a16_grouped_experts"]

# The rows of one pass: the GEMMs address their buffers with 32-bit byte offsets.
MAX_PASS_ROWS = 32768


class _Shape(msgspec.Struct, frozen=True):
    padded: int  # intermediate columns after padding
    small_rows: int  # the most rows w4a16_small_batch is faster at
    # (rows up to, tile rows, gate/up tile (columns, K), down tile (columns, K))
    tiles: tuple


# (hidden, intermediate a rank) of Qwen3.8-Flash-Next at TP4 and TP2, with 513 experts
# and 11 experts a token.
# Do not add a down tile of 384 K with 128 tile rows: its results are wrong.
_SHAPES = {
    (2560, 160): _Shape(
        padded=256,
        small_rows=12,
        tiles=(
            (256, 16, (64, 256), (128, 256)),
            (1536, 32, (128, 128), (256, 128)),
            (float("inf"), 64, (128, 128), (256, 256)),
        ),
    ),
    (2560, 320): _Shape(
        padded=384,
        small_rows=4,
        tiles=(
            (256, 16, (128, 256), (128, 128)),
            (1536, 32, (128, 128), (256, 128)),
            (float("inf"), 64, (128, 128), (256, 128)),
        ),
    ),
}


class W4a16GroupedExperts(msgspec.Struct, frozen=True):
    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    num_experts: int
    hidden: int
    inter: int
    small_rows: int
    shape: _Shape


@functools.lru_cache(maxsize=None)
def _aiter_has_grouped_gemms() -> bool:
    try:
        # The kernels' package imports flydsl, which is installed on its own.
        names = ("flydsl", "aiter.ops.flydsl.kernels.moe_2stage_a16wmix")
        return all(importlib.util.find_spec(name) is not None for name in names)
    except ImportError:  # a missing parent package
        return False


def preshuffle(weight: torch.Tensor, scale: torch.Tensor):
    """AITER's layout of row-major MXFP4 ``[E, N, K / 2]`` and E8M0 ``[E, N, K / 32]``."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    return (
        shuffle_weight(weight.view(dtypes.fp4x2), (16, 16)).view(torch.uint8),
        # K is padded to a multiple of 256.
        e8m0_shuffle(scale.view(dtypes.fp8_e8m0).flatten(0, 1)).view(torch.uint8),
    )


def _pad(w13, s13, w2, s2, padded: int):
    """Zero weights for the added columns: gate and up rows of w13, K of w2."""
    experts, rows, _ = w13.shape
    inter = rows // 2

    def pad_rows(t):
        out = t.new_zeros((experts, 2, padded, t.shape[2]))
        out[:, :, :inter] = t.view(experts, 2, inter, t.shape[2])
        return out.flatten(1, 2)

    def pad_k(t, per_byte):
        return torch.nn.functional.pad(t, (0, (padded - inter) // per_byte))

    return pad_rows(w13), pad_rows(s13), pad_k(w2, 2), pad_k(s2, 32)


def prepare(
    *,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
) -> Optional[W4a16GroupedExperts]:
    """The layer's experts in AITER's layout, or None when the shape or the AITER at
    hand is not covered. Row-major uint8 MXFP4 and E8M0 as a Quark checkpoint has them:
    w13 ``[E, 2 I, H / 2]``, gate rows before up rows, and w2 ``[E, H, I / 2]``. The
    caller can drop the tensors it passed."""
    from .w4a16_small_batch import MAX_SCALE_CODE

    num_experts, hidden, inter = w13.shape[0], w2.shape[1], w13.shape[1] // 2
    shape = _SHAPES.get((hidden, inter))
    if shape is None or not _aiter_has_grouped_gemms():
        return None
    readable = max(int(s13.max()), int(s2.max())) <= MAX_SCALE_CODE
    w13, s13, w2, s2 = _pad(w13, s13, w2, s2, shape.padded)
    w13, s13 = preshuffle(w13, s13)
    w2, s2 = preshuffle(w2, s2)
    return W4a16GroupedExperts(
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        small_rows=shape.small_rows if readable else 0,
        shape=shape,
    )


_built = set()


def build(layer: W4a16GroupedExperts, top_k: int) -> None:
    """Build every kernel a batch can take, or the first requests wait for the compiler.
    Layers of one shape share them."""
    device = layer.w13.device
    key = (device, layer.num_experts, layer.shape, layer.small_rows, top_k)
    if key in _built:
        return
    sizes = [1 << n for n in range(layer.small_rows.bit_length())]
    sizes += [layer.small_rows + 1] + [t[0] + 1 for t in layer.shape.tiles[:-1]]
    for rows in sizes:
        # The default dtype is the model's while it loads.
        ids = torch.arange(top_k, dtype=torch.int32, device=device).repeat(rows, 1)
        weights = torch.ones(ids.shape, dtype=torch.float32, device=device)
        x = torch.zeros((rows, layer.hidden), dtype=torch.bfloat16, device=device)
        w4a16_grouped_experts(layer, x, ids, weights)
    _built.add(key)


@triton.jit(do_not_specialize=["rows"])
def _sum_pairs_kernel(
    pairs_ptr,
    weights_ptr,
    out_ptr,
    rows,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Each token's sum over its weighted expert rows. A pair of weight 0 is not read:
    nothing wrote it when the sort dropped it."""
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None].to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
    mask = (row < rows) & (h < HIDDEN)
    acc = tl.zeros((BLOCK_M, BLOCK_H), tl.float32)
    for j in tl.static_range(TOP_K):
        pair = row * TOP_K + j
        weight = tl.load(weights_ptr + pair, mask=row < rows, other=0.0)
        y = tl.load(pairs_ptr + pair * HIDDEN + h, mask=mask & (weight != 0), other=0.0)
        acc += y.to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + h, acc.to(out_ptr.dtype.element_ty), mask=mask)


def w4a16_grouped_experts(
    layer: W4a16GroupedExperts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """``out[t] = sum_j topk_weights[t, j] * W2[e] @ silu_and_mul(W13[e] @ x[t])``,
    e = topk_ids[t, j], BF16 ``[S, H]``. This rank must have every expert. AITER's sort
    keeps one pair an expert of a row, so a row must not route to one twice, except with
    weight 0 (the padding rows of a graph). Captures into a CUDA graph."""
    rows, top_k = topk_ids.shape
    if rows > MAX_PASS_ROWS:
        parts = zip(*(t.split(MAX_PASS_ROWS) for t in (x, topk_ids, topk_weights)))
        return torch.cat([w4a16_grouped_experts(layer, *p) for p in parts])
    padded = layer.shape.padded
    if rows <= layer.small_rows:
        from .w4a16_small_batch import w4a16_small_batch

        return w4a16_small_batch(
            x,
            topk_ids,
            topk_weights,
            layer.w13,
            layer.s13,
            layer.w2,
            layer.s2,
            layer.inter,
            preshuffled_intermediate=padded,
        )

    from aiter.fused_moe import moe_sorting
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
        flydsl_a16w4_gemm1,
        flydsl_a16w4_gemm2,
    )

    experts, hidden = layer.num_experts, layer.hidden
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    tile_m, (n1, k1), (n2, k2) = next(t for t in layer.shape.tiles if rows <= t[0])[1:]
    # The pairs in expert order, every expert's padded to a multiple of tile_m.
    order = moe_sorting(
        ids, weights, experts, hidden, torch.bfloat16, tile_m, accumulate=False
    )
    sorted_ids, sorted_weights, sorted_experts, valid, _ = order
    common = dict(
        sorted_expert_ids=sorted_experts, cumsum_tensor=valid, NE=experts,
        D_HIDDEN=hidden, D_INTER=padded, topk=top_k, tile_m=tile_m,
    )  # fmt: skip
    act = x.new_empty((sorted_experts.numel() * tile_m, padded))
    flydsl_a16w4_gemm1(
        a_bf16=x, w1_u8=layer.w13, w1_scale_u8=layer.s13.view(-1),
        m_indices=sorted_ids, inter_sorted_bf16=act, n_tokens=rows,
        tile_n=n1, tile_k=k1, act="silu", **common,
    )  # fmt: skip
    # A weighted row a pair, rounded to BF16 before the sum (triton_kernels and
    # w4a16_small_batch sum in f32). AITER's other epilogue adds them up in place by
    # atomics, in an order that changes from run to run.
    out = x.new_empty((rows * top_k, hidden))
    flydsl_a16w4_gemm2(
        inter_sorted_bf16=act, w2_u8=layer.w2, w2_scale_u8=layer.s2.view(-1),
        sorted_token_ids=sorted_ids, sorted_weights=sorted_weights, flat_out=out,
        M_logical=rows, max_sorted=act.shape[0], tile_n=n2, tile_k=k2,
        epilog="reduce", **common,
    )  # fmt: skip
    y = x.new_empty((rows, hidden))
    block_m, block_h, warps = (4, 128, 2) if rows <= 512 else (1, 512, 4)
    _sum_pairs_kernel[(triton.cdiv(rows, block_m), triton.cdiv(hidden, block_h))](
        out,
        weights,
        y,
        rows,
        HIDDEN=hidden,
        TOP_K=top_k,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        num_warps=warps,
    )
    return y
