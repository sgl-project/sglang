"""gfx950 MoE kernels from upstream ``tlx.ops``, vendored as ``tlx_<op>.py``.

Coverage: ``moe`` (``tlx.ops.moe``, ``tlx_moe``) aligns tokens to local experts, runs the gate/up GEMM with
fused SiLU, the down GEMM, the optional per-expert post-norm (a None weight means no
norm) and the routing-weighted combine, with no host reads of device data
(HIP-graph capturable). BF16 only; K, I and H multiples of 128; 1..512 local
experts; ``next_pow2(topk) * next_pow2(H) <= 2**16``.

``moe_routing`` and ``moe_router_topk_align`` (``tlx_moe_routing``, ``tlx_moe_router_topk_align``) are the routing
front end; ``tpmoe_mxfp4`` (``tlx_tpmoe_mxfp4`` with ``tlx_moe_mxfp4``, ``tlx_moe_finalize_sharded`` and
``tlx_moe_mxfp4_mids_all_gather``) is the tensor-parallel MXFP4 decode MoE block.

``tpmoe_mxfp4`` and its workspace are collective over a CPU group (HIP IPC peer memory); its kernel uses
``tlx.local_gather``, ``tlx.local_scatter`` and ``tlx.local_reshape``, which fbtriton has and the uTLX plugin
(through 3.9.0.post8) does not. The routing kernels run on uTLX 3.9.0.post6 and later.

gfx950 only, not checked here. Runtime requirements are in ``sglang/kernels/jit/utils/tlx_runtime.py``.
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


# Limits of ``moe_routing`` / ``moe_router_topk_align``, mirrored from their ``tlx.ops`` wrappers.
_ROUTING_MAX_EXPERTS = 1024
_ROUTING_MAX_TOPK = 32


def _runtime() -> None:
    from sglang.kernels.jit.utils.tlx_runtime import (
        add_missing_hip_options,
        add_missing_triton_knobs,
    )

    add_missing_triton_knobs()
    add_missing_hip_options()


def moe_routing_supported(num_experts: int, topk: int) -> bool:
    """Whether ``moe_routing`` takes ``topk`` of ``num_experts`` (at most 1024 experts and top 32)."""
    return 1 <= num_experts <= _ROUTING_MAX_EXPERTS and 1 <= topk <= min(
        num_experts, _ROUTING_MAX_TOPK
    )


def moe_routing(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    router_multiplier: float = 1.0,
    route_scale: float = 1.0,
    eps: float = 0.0,
    splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid top-k with a selection-only correction bias: ``(topk_weights fp32, topk_ids int32)``, ``(T, topk)``.

    With ``s = sigmoid(logits * router_multiplier)``, picks the ``topk`` largest ``s + correction_bias`` (ties to
    the lower id) and weights them ``s[id] * route_scale / (sum of the picked s + eps)``. With ``splits > 1`` the
    logits are ``router_gemm_partials``' ``(splits, T, E)`` split-K partials, summed here in split order."""
    _runtime()
    from sglang.kernels.ops.moe.tlx_moe_routing import moe_routing as _moe_routing

    return _moe_routing(
        router_logits,
        correction_bias,
        topk,
        router_multiplier,
        route_scale,
        eps,
        None,
        None,
        splits=splits,
    )


def moe_router_topk_align_supported(
    x: torch.Tensor, weight: torch.Tensor, correction_bias: torch.Tensor, topk: int
) -> bool:
    """Host-only check of ``moe_router_topk_align``'s operands."""
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1]:
        return False
    E, K = weight.shape
    return (
        x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.dtype == torch.float32
        and weight.is_contiguous()
        and correction_bias.dtype == torch.float32
        and correction_bias.shape == (E,)
        and 0 < E <= _ROUTING_MAX_EXPERTS
        and E % 16 == 0
        and K % 1024 == 0
        and 1 <= topk <= min(E, _ROUTING_MAX_TOPK)
    )


def moe_router_topk_align(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    *,
    num_local_experts: int,
    local_expert_start: int,
    block_m: int,
    router_multiplier: float = 1.0,
    route_scale: float = 1.0,
    eps: float = 0.0,
):
    """FP32 router logits (``router_gemm``), ``moe_routing`` and the slot sort of the local experts into
    ``block_m``-padded blocks, in three launches, bitwise equal to those ops in sequence. Returns
    ``(topk_weights, topk_ids, sorted_ids, expert_ids, num_tokens_post_padded)``."""
    _runtime()
    from sglang.kernels.ops.moe.tlx_moe_router_topk_align import (
        moe_router_topk_align as _fused,
    )

    return _fused(
        x,
        weight,
        correction_bias,
        topk,
        num_local_experts,
        local_expert_start,
        block_m,
        router_multiplier,
        route_scale,
        eps,
    )


def tpmoe_mxfp4_workspace(H: int, group, boundary_cols: int = 0):
    """Buffers of ``tpmoe_mxfp4`` for rows of width ``H`` on the current device; ``group`` is a CPU group of 2, 4 or
    8 ranks. ``boundary_cols`` (the unpooler's output width) enables ``boundary=``. Collective."""
    import torch.distributed as dist

    _runtime()
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import TpExpertsWorkspace

    world = dist.get_world_size(group)
    return TpExpertsWorkspace(int(H), int(H) // world, group, int(boundary_cols))


def tpmoe_mxfp4_prepare_weights(w13, w13_scale, w2, w2_scale):
    """This rank's slices of every expert in the Quark layout (gate rows ``[r I_R, (r + 1) I_R)`` then the same up
    rows; down rows of output columns ``[r C, (r + 1) C)``) -> the layout of ``tpmoe_mxfp4``, once at load time."""
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import prepare_tp_w2, prepare_tp_w13

    return prepare_tp_w13(w13, w13_scale) + prepare_tp_w2(w2, w2_scale)


def tpmoe_mxfp4_supported(
    x: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, world: int
) -> bool:
    """Host-only check of ``tpmoe_mxfp4``'s envelope: 1-64 BF16 rows of 4096, top 1-8 of 32-256 experts, world
    2, 4 or 8."""
    from sglang.kernels.jit.utils.tlx_runtime import tpmoe_mxfp4_accepts

    return (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and topk_ids.dim() == 2
        and topk_ids.shape[0] == x.shape[0]
        and tpmoe_mxfp4_accepts(
            x.shape[0], x.shape[1], topk_ids.shape[1], num_experts, world
        )
    )


def tpmoe_mxfp4(
    x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, **kwargs
):
    """The decode MoE block of tensor-parallel MXFP4 experts in one launch: MXFP4 quantization of ``x``, both
    expert GEMMs, the intermediate all-gather and the sharded finalize, returning this rank's ``H / world`` output
    columns; with ``boundary=`` (``tlx_tpmoe_mxfp4.TpBoundary``) also the unpooler slice, its all-reduce and the
    FFN boundary, returning ``(next attention input, new stream)``. Keyword arguments are the vendored kernel's."""
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import tpmoe_mxfp4 as _tpmoe

    return _tpmoe(
        x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, **kwargs
    )
