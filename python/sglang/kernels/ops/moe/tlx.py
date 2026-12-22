"""gfx950 MoE kernels from upstream ``tlx.ops``, vendored as ``tlx_<op>.py``.

Coverage: ``moe`` (``tlx.ops.moe``, ``tlx_moe``) aligns tokens to local experts, runs the gate/up GEMM with
fused SiLU, the down GEMM, the optional per-expert post-norm (a None weight means no
norm) and the routing-weighted combine, with no host reads of device data
(HIP-graph capturable). BF16 only; K, I and H multiples of 128; 1..512 local
experts; ``next_pow2(topk) * next_pow2(H) <= 2**16``; gfx950 only, not checked here.
Runtime requirements are in ``sglang/kernels/jit/utils/tlx_runtime.py``.
"""

import torch

# Kernel limits, mirrored from the ``tlx.ops.moe`` wrapper and its gfx950 catalog entry.
_MOE_DIM_MULTIPLE = 128
_MOE_MAX_LOCAL_EXPERTS = 512
_MOE_MAX_FINALIZE_TILE = 1 << 16


def moe_mxfp4_sort_quant_supported(
    x: torch.Tensor, topk_ids: torch.Tensor, block_m: int
) -> bool:
    """Host-only check that the vendored ``moe_mxfp4_sort_quant`` handles these operands; never reads device data."""
    from sglang.kernels.ops.moe.tlx_moe_mxfp4_sort_quant import MAX_TOKENS

    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_TOKENS
        and x.shape[1] % 256 == 0
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and block_m == 32
        and topk_ids.dtype == torch.int32
        and topk_ids.shape[0] == x.shape[0]
    )


def moe_mxfp4_sort_quant(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    local_start: int,
    num_local: int,
    num_experts: int,
    block_m: int,
):
    """(MXFP4 activations, sorted_ids, sorted_expert_ids, num_valid_ids, sorted scales) for experts
    ``[local_start, local_start + num_local)`` of ``num_experts``.

    Upstream ``tlx.ops.moe_mxfp4_sort_quant``, vendored as ``tlx_moe_mxfp4_sort_quant``: the stage-1 inputs of
    AITER's A4W4 MoE in one launch: the expert-masked ``moe_sorting`` outputs, the MXFP4 activations and the sorted
    MFMA-tiled E8M0 scales, equal to ``moe_sorting`` + ``mxfp4_quant_rows`` + ``moe_mxfp4_sort`` on every byte the
    GEMMs read. Rejected (see ``moe_mxfp4_sort_quant_supported``): more than 64 rows, K not a multiple of 256,
    BLOCK_M other than 32, non-BF16 activations, non-int32 ids. Plain Triton (no TLX primitives), so stock ROCm
    Triton runs it.
    """
    from sglang.kernels.ops.moe.tlx_moe_mxfp4_sort_quant import (
        moe_mxfp4_sort_quant as _moe_mxfp4_sort_quant,
    )

    return _moe_mxfp4_sort_quant(
        x, topk_ids.contiguous(), local_start, num_local, num_experts, block_m
    )


def moe_supported(
    x: torch.Tensor, topk_ids: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor
) -> bool:
    """Host-only check that the vendored ``moe`` handles these shapes; never reads device data."""
    if x.dtype != torch.bfloat16 or w13.dtype != x.dtype or w2.dtype != x.dtype:
        return False
    num_experts, two_i, k = w13.shape
    inter = two_i // 2
    hidden = w2.shape[1]
    if two_i % 2 or k != x.shape[1] or w2.shape != (num_experts, hidden, inter):
        return False
    if any(d <= 0 or d % _MOE_DIM_MULTIPLE for d in (k, inter, hidden)):
        return False
    if not 1 <= num_experts <= _MOE_MAX_LOCAL_EXPERTS:
        return False
    topk = topk_ids.shape[1]
    tile = (1 << (topk - 1).bit_length()) * (1 << (hidden - 1).bit_length())
    return 1 <= tile <= _MOE_MAX_FINALIZE_TILE
