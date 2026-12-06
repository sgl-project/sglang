"""NVFP4 expert GEMMs on Hopper through Humming's WGMMA indexed GEMM, for rows that
fill its large M tiles. They read inkling2_marlin_sm90's weights: the packed codes are
Humming's layout byte for byte, and a Marlin scale byte is the unsigned E5M3 code of
128 x the E4M3 block scale, with the middle two bytes of each 32-bit word swapped.
Each GEMM swaps them back into one shared scratch and reads them as float8e5m3 with
a 2**-7 tensor scale, so the scales are stored once. Stream-K is off everywhere: its
split partials are summed in BF16 on the output, where Marlin reduces in FP32."""

import functools
import json
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

COMPUTE_CONFIG = json.dumps({"use_f16_accum": False, "gemm_type": "indexed"})
# Undoes the 128 folded into the Marlin scale bytes.
SCALE_2 = 2.0**-7
# With num_warps=8 the swap runs at 54% to 70% of H200 DRAM peak (ncu); not tuned.
SWAP_BLOCK = 4096
# Least expected local rows x hidden size worth Humming: with few local experts its
# tiles do not fill the GPU. Measured on H200 with Mini's EP4 rank (32 experts,
# hidden 2304): skewed routes 0.93x to 0.98x of Marlin up to 1792 rows (896 tokens),
# 1.23x and up from 1920 rows (960 tokens); rows in between were not measured.
MIN_LOCAL_WORK = 1920 * 2304
# Per device, a buffer as large as the largest scale tensor packed so far. Expert
# layers run one at a time on the forward stream, so they share it.
_scratch = {}


class HummingWeights(NamedTuple):
    layer_config: str
    tuning_config: str
    # (min_m, max_m, block M) of each interval of tuning_config.
    tiles: tuple
    weight: torch.Tensor
    scale: torch.Tensor
    # A view of the buffer the scales were packed with, which stays allocated for
    # CUDA graphs that captured it even if a later, larger pack replaces it.
    scratch: torch.Tensor
    scale_2: torch.Tensor


def available(device):
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    try:
        import humming  # noqa: F401
    except ImportError:
        return False
    return True


def _layer_config(n, k, experts, device):
    from humming import dtypes
    from humming.config import WeightScale2Type, WeightScaleType
    from humming.schema import HummingWeightSchema
    from humming.transform import prepare_layer_config

    schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e5m3,
        weight_scale_group_size=16,
        weight_scale_type=WeightScaleType.GROUP,
        weight_scale_2_type=WeightScale2Type.TENSOR,
    )
    return prepare_layer_config(
        shape_n=n,
        shape_k=k,
        weight_schema=schema,
        num_experts=experts,
        torch_dtype=torch.bfloat16,
        device=device,
    )


@functools.cache
def _kernels(n, k, experts, device):
    """Humming's indexed heuristic table for this shape with stream-K off, built now."""
    from humming.kernel.humming import HummingKernel
    from humming.tune import get_heuristics_config

    config = _layer_config(n, k, experts, device)
    table = [
        [lo, hi, dict(cfg, use_stream_k=False)]
        for lo, hi, cfg in get_heuristics_config(
            config, gemm_type="indexed", device=device.index
        )
    ]
    layer_config, tuning_config = config.to_str(), json.dumps(table)
    HummingKernel.prepare_kernels(
        layer_config, COMPUTE_CONFIG, tuning_config, device.index
    )
    tiles = tuple((lo, hi, int(cfg["block_shape"][0])) for lo, hi, cfg in table)
    return layer_config, tuning_config, tiles


def pack(marlin, n, k):
    """Humming's view of an NVFP4 marlin_sm90.repack() result of n x k experts."""
    weight, scale, _ = marlin
    scale = scale.view(torch.uint8)
    scratch = _scratch.get(weight.device)
    if scratch is None or scratch.numel() < scale.numel():
        scratch = _scratch[weight.device] = scale.new_empty(scale.numel())
    return HummingWeights(
        *_kernels(n, k, weight.shape[0], weight.device),
        weight=weight,
        scale=scale,
        scratch=scratch[: scale.numel()].view_as(scale),
        scale_2=weight.new_full((weight.shape[0],), SCALE_2, dtype=torch.float32),
    )


def _tile(weights, valid_m):
    # The launcher's interval rule: min_m < m <= max_m, max_m <= 0 is unbounded.
    return next(
        block_m
        for lo, hi, block_m in weights.tiles
        if lo < valid_m and (hi <= 0 or valid_m <= hi)
    )


def route(packs, counts, offsets, rows, dst2src, valid_m):
    """{block M: marlin_sm90.route()} for the kernels the given packs run at valid_m
    rows; GEMMs with the same tile share one routing."""
    return {
        tile: marlin_sm90.route(counts, offsets, rows, rows, dst2src, block_size=tile)
        for tile in {_tile(w, valid_m) for w in packs}
    }


@triton.jit
def _swap_middle_bytes(Src, Dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    word = tl.load(Src + offs, mask)
    # -16776961 is 0xFF0000FF as an int32.
    word = (word & -16776961) | ((word & 0xFF00) << 8) | ((word >> 8) & 0xFF00)
    tl.store(Dst + offs, word, mask)


def _swapped_scales(weights):
    src, dst = weights.scale.view(torch.int32), weights.scratch.view(torch.int32)
    _swap_middle_bytes[(triton.cdiv(src.numel(), SWAP_BLOCK),)](
        src, dst, src.numel(), BLOCK=SWAP_BLOCK, num_warps=8
    )
    return weights.scratch


def gemm(xq, weights, out_size, routings, top_k, valid_m):
    """marlin_sm90.gemm() on Humming: routings is route()'s result, and valid_m, the
    expected row count of the local experts, picks the kernel."""
    from humming.ops import humming_gemm

    sorted_ids, expert_ids, num_padded, _ = routings[_tile(weights, valid_m)]
    out = xq.new_empty((xq.shape[0] * top_k, out_size), dtype=torch.bfloat16)
    humming_gemm(
        layer_config=weights.layer_config,
        inputs=xq,
        weight=weights.weight,
        weight_scale=_swapped_scales(weights),
        weight_scale_2=weights.scale_2,
        compute_config=COMPUTE_CONFIG,
        tuning_config=weights.tuning_config,
        outputs=out,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_padded,
        top_k=top_k,
        valid_shape_m=valid_m,
    )
    return out
