# SPDX-License-Identifier: Apache-2.0
"""gfx950 AITER MXFP8 GEMM: plain or (16, 16)-preshuffled FP8 weights with 1x32 or
32x32 ue8m0 scales. FP8 activations are [M, K] with [M, K/32] ue8m0 scales.
AITER uses tuned configs when available and heuristics otherwise."""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from typing import Optional

import torch

from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_operand
from sglang.srt.environ import envs

_DECODE_MAX_M = 16
_PREFILL_MIN_M = 4096
_TUNED_1X32_CACHE_TABLE: dict | None = None
_TUNED_1X32_CACHE_NK: frozenset[tuple[int, int]] = frozenset()


@cache
def aiter_has_preshuffled_mxfp8(w_scale_block: str = "32x32") -> bool:
    try:
        from aiter import gemm_a8w8_blockscale_group32_supported

        return bool(
            gemm_a8w8_blockscale_group32_supported(w_scale_block, bpreshuffle=True)
        )
    except ImportError:
        pass
    try:
        from aiter.ops.flydsl.batched_gemm_a8w8 import bmm_a8w8_mxfp8_supported

        return bool(bmm_a8w8_mxfp8_supported(w_scale_block))
    except ImportError:
        return False


def _tuned_1x32_nk_from_table(
    table: dict, gfx: str, cu_num: int, base_gfx: str
) -> frozenset[tuple[int, int]]:
    # Match get_mxscale_bpreshuffle_config's base-arch fallback before filtering by w_scale_block.
    if base_gfx != gfx and gfx not in {key[0] for key in table}:
        gfx = base_gfx
    ms_by_nk: dict[tuple[int, int], list[int]] = defaultdict(list)
    for key in table:
        if key[0] == gfx and key[1] == cu_num and key[5] == "1x32":
            ms_by_nk[(key[3], key[4])].append(key[2])
    # Exclude decode-only tuning entries.
    return frozenset(
        nk
        for nk, ms in ms_by_nk.items()
        if min(ms) <= _DECODE_MAX_M and max(ms) >= _PREFILL_MIN_M
    )


def aiter_mxfp8_1x32_tuned_nk() -> frozenset[tuple[int, int]]:
    global _TUNED_1X32_CACHE_TABLE, _TUNED_1X32_CACHE_NK
    try:
        from aiter.jit.utils.build_targets import base_gfx_arch
        from aiter.jit.utils.chip_info import get_cu_num
        from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
        from aiter.ops.gemm_op_a8w8 import _load_mxscale_bpreshuffle_tuned
    except (ImportError, AttributeError):
        return frozenset()

    table = _load_mxscale_bpreshuffle_tuned()
    if _TUNED_1X32_CACHE_TABLE is not table:
        gfx = get_gfx()
        _TUNED_1X32_CACHE_NK = _tuned_1x32_nk_from_table(
            table, gfx, get_cu_num(), base_gfx_arch(gfx)
        )
        _TUNED_1X32_CACHE_TABLE = table
    return _TUNED_1X32_CACHE_NK


def aiter_mxfp8_1x32_shape_tuned(n: int, k: int) -> bool:
    return (n, k) in aiter_mxfp8_1x32_tuned_nk()


def aiter_preshuffle_supported(n: int, k: int, w_scale_block: str = "32x32") -> bool:
    """Whether an [N, K] weight of the aiter route is kept (16, 16)-preshuffled."""
    env_val = envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.get()
    enabled = (w_scale_block == "1x32") if env_val is None else env_val
    n_align = 32 if w_scale_block == "1x32" else 16
    return (
        enabled
        and n % n_align == 0
        and k % 32 == 0
        and aiter_has_preshuffled_mxfp8(w_scale_block)
    )


def aiter_mxfp8_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_ue8m0: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    weight_preshuffled: bool = False,
) -> torch.Tensor:
    """FP8 input uses [M, K/32] ue8m0 scales; preshuffled weights use (16, 16) tiles."""
    input_2d = input.view(-1, input.shape[-1])
    n = weight.shape[0]
    out_dtype = (
        input_2d.dtype
        if input_2d.dtype in (torch.float16, torch.bfloat16)
        else torch.bfloat16
    )
    if input_2d.shape[0] == 0:
        out = input_2d.new_empty((0, n), dtype=out_dtype)
    else:
        from aiter import gemm_a8w8_blockscale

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
    if out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out.view(*input.shape[:-1], n)
