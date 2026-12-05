# SPDX-License-Identifier: Apache-2.0
"""gfx950 aiter dense route for 32x32-block ue8m0 fp8 checkpoints: aiter's MXFP8 A8W8 GEMM on the
plain [N, K] fp8 weight and its compact [N/32, K/32] ue8m0 block scales, with the activation as fp8 +
ue8m0 [M, K/32]; aiter picks the kernel config from its tuned MXFP8 tables."""

from __future__ import annotations

import importlib.util
from functools import cache
from typing import Optional

import torch
from aiter import gemm_a8w8_blockscale

from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_operand
from sglang.srt.environ import envs


@cache
def _aiter_has_preshuffled_mxfp8() -> bool:
    # gemm_a8w8_blockscale forwards preshuffled group32 operands to FlyDSL since ROCm/aiter#5896
    return importlib.util.find_spec("aiter.ops.flydsl.batched_gemm_a8w8") is not None


# (N, K) of the DeepSeek-V4.1-Flash dense MXFP8 weights where aiter's preshuffled FlyDSL GEMM
# is not slower than the Triton group32 GEMM on the plain weight at any row count this route
# serves (24-2040; MI355X, cold weights, graph-captured). From 2048 rows the in-tree FlyDSL
# kernel on the shuffled weight (b_shuffled) runs at 0.98-1.18x of it on the plain weight.
# Left out because they are slower preshuffled:
# - (1280, 5120), DSpark draft wq_a: aiter has no tuned preshuffled row for it; 0.62-0.88x
#   at 19 of the 24 row counts.
# - (512, 5120), DSpark draft wkv: 0.96-0.97x at 24, 48 and 84 rows. The draft's stacked
#   commit-KV GEMM over the three stages' wkv follows this entry, so it stays row-major too.
MXFP8_AITER_PRESHUFFLE_DEFAULT_SHAPES = frozenset(
    {
        (5120, 8192),  # wo_b: 1.03-1.56x
        (4608, 5120),  # shared expert gate_up: 1.12-1.54x
        (32768, 1280),  # wq_b: 1.01-1.46x
        (5120, 2304),  # shared expert down: 1.08-1.52x
        (4096, 1280),  # indexer wq_b: 1.05-1.53x
        (25600, 6144),  # Engram wkv: 1.15-1.95x
        (1792, 5120),  # wqkv_a: 0.99-1.50x (0.99x at 84 rows)
        (5120, 15360),  # DSpark main_proj: 1.08-1.55x
    }
)


def _preshuffle_shapes() -> Optional[frozenset]:
    """The (N, K) allowlist: SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES, the defaults when it is
    empty, or None ("all") to allow every shape. Read once per dense layer at load."""
    spec = envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES.get().strip()
    if not spec:
        return MXFP8_AITER_PRESHUFFLE_DEFAULT_SHAPES
    if spec.lower() == "all":
        return None
    shapes = set()
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        try:
            n, k = (int(v) for v in item.split("x"))
        except ValueError:
            n = k = 0
        if n < 1 or k < 1:
            raise ValueError(
                "SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES: expected 'all' or comma-separated "
                f"NxK with N, K >= 1, got {item!r}"
            )
        shapes.add((n, k))
    if not shapes:
        raise ValueError(
            f"SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES: no NxK shape in {spec!r}"
        )
    return frozenset(shapes)


def aiter_preshuffle_supported(n: int, k: int) -> bool:
    """Whether an [N, K] weight of the aiter route is kept (16, 16)-preshuffled."""
    if not envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.get():
        return False
    allowed = _preshuffle_shapes()
    return (
        n % 16 == 0
        and k % 32 == 0
        and (allowed is None or (n, k) in allowed)
        and _aiter_has_preshuffled_mxfp8()
    )


def aiter_mxfp8_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_ue8m0: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    weight_preshuffled: bool = False,
) -> torch.Tensor:
    """Dense linear of the aiter route. input is bf16 (plain or on the fp8 grid, where the per-32
    requant is exact), or fp8 e4m3 with input_scale ue8m0 [M, K/32]. weight_preshuffled: weight is
    aiter's (16, 16) shuffle of the [N, K] weight (aiter_preshuffle_supported)."""
    input_2d = input.view(-1, input.shape[-1])
    n = weight.shape[0]
    if input_2d.shape[0] == 0:
        out = input_2d.new_empty((0, n), dtype=torch.bfloat16)
    else:
        xq, xs = mxfp8_operand(input_2d, input_scale)
        out = gemm_a8w8_blockscale(
            xq,
            weight,
            xs,
            weight_scale_ue8m0,
            dtype=torch.bfloat16,
            isBpreshuffled=weight_preshuffled,
        )
    if bias is not None:
        out = out + bias
    return out.view(*input.shape[:-1], n)
