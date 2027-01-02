"""Batches of more than ``MAX_ROWS`` rows of the same experts, on AITER's BF16 x MXFP4
grouped GEMMs for gfx942 (``moe_2stage_a16wmix``).

They read the weights in AITER's preshuffled layout, so a layer comes from ``prepare(...,
preshuffle=True)``: the small-batch kernels then read that layout too, and one copy of
the weights serves every batch.

Numerics against the triton_kernels path: the same products in another order, SwiGLU in
f32 where that path rounds to BF16 after each op, and a pair's row rounded to BF16
before the top-k sum.
"""

import functools
import importlib.util
from typing import Optional

import torch

from . import HIDDEN, MAX_ROWS, W4a16Experts

__all__ = ["aiter_has_grouped_gemms", "build", "grouped_experts_gfx942", "preshuffle"]

# AITER's "swiglu" is SwiGLU-OAI at this slope alone; its clamp is an argument.
SWIGLU_ALPHA = 1.702

# The rows of one pass: the GEMMs address their buffers with 32-bit byte offsets.
MAX_PASS_ROWS = 32768

# (inter, top-k) -> (rows up to, tile rows, gate/up tile (columns, K), down tile (columns, K)).
# Measured with 128 experts, 768 columns on MI300X and 1536 on MI325X; 512 columns with
# 256 experts on MI325X.
_TILES = {
    (768, 4): (
        (96, 16, (64, 256), (128, 256)),
        (256, 16, (128, 128), (128, 256)),
        (1536, 32, (128, 128), (256, 128)),
        (float("inf"), 64, (128, 128), (256, 128)),
    ),
    (512, 8): (
        (256, 16, (128, 128), (128, 256)),
        (1536, 32, (128, 128), (256, 128)),
        (float("inf"), 64, (128, 128), (256, 128)),
    ),
    (1536, 4): (
        (128, 16, (64, 256), (128, 128)),
        (1536, 32, (128, 128), (256, 128)),
        (float("inf"), 64, (128, 128), (256, 128)),
    ),
}


# (inter, top-k) -> the most rows the small-batch kernel is the faster one for.
_SMALL_BATCH_ROWS = {(768, 4): 32, (1536, 4): 32, (512, 8): 24}


def small_batch_rows(layer: W4a16Experts) -> int:
    return _SMALL_BATCH_ROWS[layer.inter, layer.top_k]


@functools.lru_cache(maxsize=None)
def aiter_has_grouped_gemms() -> bool:
    try:
        name = "aiter.ops.flydsl.kernels.moe_2stage_a16wmix"
        return importlib.util.find_spec(name) is not None
    except ImportError:  # a missing parent package
        return False


# limit None is plain SwiGLU: Mistral-Large-4 at TP8 and GLM-5.4 at TP4.
_PLAIN_SWIGLU = ((768, 4), (512, 8))


def covers(inter: int, top_k: int, alpha: float, limit: Optional[float]) -> bool:
    shape = (inter, top_k)
    measured = shape in _PLAIN_SWIGLU if limit is None else alpha == SWIGLU_ALPHA
    return shape in _TILES and measured and aiter_has_grouped_gemms()


def preshuffle(weight: torch.Tensor, scale: torch.Tensor):
    """AITER's layout of triton_kernels' ``[E, K / 2, N]`` and ``[E, K / 32, N]`` views."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    weight, scale = weight.transpose(1, 2), scale.transpose(1, 2)
    return (
        shuffle_weight(weight.view(dtypes.fp4x2), (16, 16)).view(torch.uint8),
        # K is padded to a multiple of 256.
        e8m0_shuffle(scale.view(dtypes.fp8_e8m0).flatten(0, 1)).view(torch.uint8),
    )


@functools.lru_cache(maxsize=None)
def _sum_kernel(device, top_k: int):
    import flydsl.compiler as flyc

    from . import combine

    z = torch.zeros(1, dtype=torch.int32, device=device).data_ptr()
    stream = torch.cuda.current_stream(device)
    return flyc.compile(combine.build_bf16_sum(top_k), z, z, z, z, 0, stream)


# Which experts AITER's sort keeps: all but one more, where the unrouted pairs go.
# It reads this table at every index unchecked, so a -1 must not reach it.
@functools.lru_cache(maxsize=None)
def _expert_mask(num_experts: int, device):
    mask = torch.ones(num_experts + 1, dtype=torch.int32, device=device)
    mask[num_experts] = 0
    return mask


def _tile(inter: int, top_k: int, rows: int):
    return next(tile for tile in _TILES[inter, top_k] if rows <= tile[0])[1:]


def build(layer: W4a16Experts, num_experts: int, limit: Optional[float]) -> None:
    """Build every kernel a batch can take, or the first requests wait for the compiler."""
    device = layer.owners[0].device
    rows = MAX_ROWS + 1
    for bound, *_ in _TILES[layer.inter, layer.top_k]:
        # The default dtype is the model's while it loads.
        ids = torch.arange(layer.top_k, dtype=torch.int32, device=device).repeat(
            rows, 1
        )
        weights = torch.ones(ids.shape, dtype=torch.float32, device=device)
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        grouped_experts_gfx942(
            layer, x, ids, weights, num_experts=num_experts, limit=limit
        )
        rows = bound + 1


def grouped_experts_gfx942(
    layer: W4a16Experts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    limit: Optional[float],
) -> torch.Tensor:
    """The routed experts' output, BF16 ``[S, 6144]``, for any number of rows.

    x: BF16 ``[S, 6144]``. topk_ids and topk_weights: ``[S, top_k]``; a pair whose index is
    negative or whose weight is zero adds nothing. A row must not route to an expert
    twice: AITER's sort keeps one pair an expert. Without a limit the experts are plain
    SwiGLU, silu(gate) * up. Captures into a CUDA graph."""
    from aiter.fused_moe import moe_sorting
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
        flydsl_a16w4_gemm1,
        flydsl_a16w4_gemm2,
    )

    assert layer.preshuffled
    if tuple(topk_ids.shape) != (x.shape[0], layer.top_k):
        raise ValueError(f"topk_ids {topk_ids.shape} of {x.shape[0]} rows")
    if x.shape[0] > MAX_PASS_ROWS:
        parts = zip(*(t.split(MAX_PASS_ROWS) for t in (x, topk_ids, topk_weights)))
        kw = dict(num_experts=num_experts, limit=limit)
        return torch.cat([grouped_experts_gfx942(layer, *p, **kw) for p in parts])
    w13, s13, w2, s2 = layer.owners
    rows, inter = x.shape[0], layer.inter
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    tile_m, (n1, k1), (n2, k2) = _tile(inter, layer.top_k, rows)
    # The pairs in expert order, every expert's padded to a multiple of tile_m.
    sorted_ids, sorted_weights, experts, valid, _ = moe_sorting(
        torch.where(ids < 0, num_experts, ids), weights, num_experts + 1, HIDDEN,
        torch.bfloat16, tile_m, expert_mask=_expert_mask(num_experts, x.device),
    )  # fmt: skip
    common = dict(
        sorted_expert_ids=experts, cumsum_tensor=valid, NE=num_experts,
        D_HIDDEN=HIDDEN, D_INTER=inter, topk=layer.top_k, tile_m=tile_m,
    )  # fmt: skip
    act = x.new_empty((experts.numel() * tile_m, inter))
    flydsl_a16w4_gemm1(
        a_bf16=x, w1_u8=w13, w1_scale_u8=s13.view(-1), m_indices=sorted_ids,
        inter_sorted_bf16=act, n_tokens=rows, tile_n=n1, tile_k=k1,
        act="silu" if limit is None else "swiglu",
        swiglu_limit=float("inf") if limit is None else limit, **common,
    )  # fmt: skip
    # A weighted row a pair. AITER's other epilogue adds them up in place by atomics,
    # in an order that changes from run to run.
    y = x.new_empty((rows * layer.top_k, HIDDEN))
    flydsl_a16w4_gemm2(
        inter_sorted_bf16=act, w2_u8=w2, w2_scale_u8=s2.view(-1),
        sorted_token_ids=sorted_ids, sorted_weights=sorted_weights, flat_out=y,
        M_logical=rows, max_sorted=act.shape[0], tile_n=n2, tile_k=k2,
        epilog="reduce", **common,
    )  # fmt: skip
    out = torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device)
    _sum_kernel(x.device, layer.top_k)(
        y.data_ptr(), ids.data_ptr(), weights.data_ptr(), out.data_ptr(), rows, stream
    )
    return out
