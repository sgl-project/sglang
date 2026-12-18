from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generator, NamedTuple, Optional, cast

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.kernels.ops.quantization.fp8_kernel import (
    per_token_group_quant_fp8,
    scaled_fp8_quant,
)

# Import to register custom ops for torch.compile compatibility
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
    is_tensor_in_symmetric_mempool,
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe.flashinfer_trtllm_moe import (
    trtllm_fp8_block_scale_moe_out_wrapper,
    trtllm_fp8_block_scale_routed_moe_out_wrapper,
    trtllm_fp8_per_tensor_scale_moe_wrapper,
    trtllm_fp8_per_tensor_scale_routed_moe_out_wrapper,
)
from sglang.srt.layers.moe.moe_runner import q38_fused_routing
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils.common import (
    is_flashinfer_available,
    next_power_of_2,
)

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()
_Q38C_MK_MOE_ENABLED = os.environ.get("SGLANG_Q38C_MK_MOE", "0") == "1"
_Q38_FUSED_ROUTING = envs.SGLANG_ENABLE_Q38_FUSED_ROUTING.get()

logger = __import__("logging").getLogger(__name__)

_deferred_finalize_enabled: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "flashinfer_trtllm_deferred_finalize_enabled", default=False
)

_TRTLLM_MOE_PDL_MAX_TOKENS = envs.SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS.get()


def trtllm_moe_enable_pdl(num_tokens: int) -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return (
        not getattr(get_forward(), "sp_active", False)
        and is_arch_support_pdl()
        and num_tokens <= _TRTLLM_MOE_PDL_MAX_TOKENS
    )


@dataclass
class FlashInferTrtllmDeferredFinalizeOutput:
    gemm2_out: torch.Tensor
    expert_weights: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    top_k: int


@contextmanager
def flashinfer_trtllm_deferred_finalize_context(
    enabled: bool = True,
) -> Generator[None, None, None]:
    token = _deferred_finalize_enabled.set(enabled)
    try:
        yield
    finally:
        _deferred_finalize_enabled.reset(token)


def is_deferred_finalize_enabled() -> bool:
    return _deferred_finalize_enabled.get()


def finalize_flashinfer_trtllm_deferred_output(
    deferred_output: FlashInferTrtllmDeferredFinalizeOutput,
    shared_output: Optional[torch.Tensor],
) -> torch.Tensor:
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared

    return moe_finalize_fuse_shared(
        deferred_output.gemm2_out,
        deferred_output.expanded_idx_to_permuted_idx,
        deferred_output.expert_weights,
        shared_output,
        deferred_output.top_k,
        enable_pdl=trtllm_moe_enable_pdl(deferred_output.expert_weights.shape[0]),
    )


def _make_deferred_finalize_output(
    result,
    *,
    top_k: int,
) -> FlashInferTrtllmDeferredFinalizeOutput:
    """Validate and adapt FlashInfer's ``do_finalize=False`` output ABI."""
    gemm2_out, expert_weights, expanded_idx_to_permuted_idx = result[:3]
    # FlashInfer >= 0.6.18 types this buffer by content (flashinfer #3595):
    # bf16 for packed routing, the caller's dtype for unpacked routing.
    if expert_weights.dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError(
            "FlashInfer deferred finalize must return BF16 or FP32 expert weights, got "
            f"{expert_weights.dtype}"
        )
    if gemm2_out.dtype != torch.bfloat16:
        raise RuntimeError(
            "FlashInfer deferred finalize must return BF16 GEMM2 output, got "
            f"{gemm2_out.dtype}"
        )
    if expanded_idx_to_permuted_idx.dtype != torch.int32:
        raise RuntimeError(
            "FlashInfer deferred finalize must return Int32 permuted indices, got "
            f"{expanded_idx_to_permuted_idx.dtype}"
        )
    return FlashInferTrtllmDeferredFinalizeOutput(
        gemm2_out=gemm2_out,
        expert_weights=expert_weights,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        top_k=top_k,
    )


class Nvfp4RoutedInputPreQuant(NamedTuple):
    """NVFP4 linear-layout quant of the routed MoE input, produced by the same
    fp4_quantize call the runner would make. ``ready`` is recorded on the
    producing stream; the runner waits on it before the routed MoE op."""

    x_fp4: torch.Tensor
    x_sf: torch.Tensor
    ready: Optional[torch.cuda.Event]


def quantize_nvfp4_routed_input(
    hidden_states: torch.Tensor, input_scale_quant: torch.Tensor
) -> Nvfp4RoutedInputPreQuant:
    """Quantize on the current stream and record the event the runner waits on."""
    x_fp4, x_sf = quantize_hidden_states_fp4(hidden_states, input_scale_quant)
    ready = torch.cuda.current_stream().record_event()
    return Nvfp4RoutedInputPreQuant(x_fp4, x_sf, ready)


def round_up_to_multiple(x: int, m: int) -> int:
    """Round up *x* to the nearest multiple of *m*."""
    return (x + m - 1) // m * m


if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

if is_flashinfer_available():
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm_pdl import (
        apply_trtllm_moe_sm107_pdl,
    )
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    apply_trtllm_moe_sm107_pdl()
else:
    fp4_quantize = None

_flashinfer_trtllm_shuffle_row_indices_cache_mxfp8: dict[
    tuple, dict[str, torch.Tensor]
] = {}


def clear_mxfp8_shuffle_index_cache() -> None:
    """Drop the cached MXFP8 MoE row-index permutations.
    The cached index tensors are GPU-resident; sglang reuses the weights-region
    memory across weight-update cycles
    """
    _flashinfer_trtllm_shuffle_row_indices_cache_mxfp8.clear()


def _is_gated(layer: Module) -> bool:
    """Return whether the MoE layer uses a gated activation (default True)."""
    is_gated = (
        getattr(layer, "moe_runner_config", None) and layer.moe_runner_config.is_gated
    )
    return True if is_gated is None else is_gated


FlashInferRouting = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _get_routing_for_flashinfer_routed(
    topk_output, *, promote_half_scores: bool = False
) -> FlashInferRouting:
    """Return routed IDs/scores, optionally widening FP16 for native FP8 kernels."""
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if TopKOutputChecker.format_is_packed(topk_output):
        return topk_output.packed_topk_ids

    assert TopKOutputChecker.format_is_standard(topk_output)
    weights = topk_output.topk_weights
    if promote_half_scores and weights.dtype == torch.float16:
        # FP8 providers accept BF16/FP32 scores. Widen and make contiguous in
        # one copy, retaining the values already rounded by the router.
        weights = weights.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    else:
        weights = weights.contiguous()
    return topk_output.topk_ids.contiguous(), weights


def _routing_top_k(routing: FlashInferRouting) -> int:
    """Both routing forms carry top_k as the last dim of their ids tensor."""
    ids = routing[0] if isinstance(routing, tuple) else routing
    return ids.shape[1]


def _align_fp8_moe_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    is_gated: bool,
    min_alignment: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad intermediate size so FlashInfer TRTLLM FP8 kernels' alignment holds.

    Returns (w13, w2, padded_intermediate).
    """
    num_experts, hidden_size, intermediate = w2.shape

    padded_intermediate = round_up_to_multiple(intermediate, min_alignment)
    if padded_intermediate == intermediate:
        return w13, w2, intermediate

    logger.info(
        "FP8 MoE: padding intermediate size from %d to %d (alignment=%d)",
        intermediate,
        padded_intermediate,
        min_alignment,
    )

    up_mult = 2 if is_gated else 1
    padded_gate_up = up_mult * padded_intermediate

    padded_w13 = w13.new_zeros((num_experts, padded_gate_up, w13.shape[2]))
    padded_w13[:, : w13.shape[1], :] = w13

    padded_w2 = w2.new_zeros((num_experts, hidden_size, padded_intermediate))
    padded_w2[:, :, :intermediate] = w2

    return padded_w13, padded_w2, padded_intermediate


def align_fp8_moe_weights_for_flashinfer_trtllm(
    layer: Module, swap_w13_halves: bool = False
) -> None:
    """Prepare FP8 MoE weights/scales for FlashInfer TRT-LLM kernels.

    Args:
        layer: The MoE layer to process.
        swap_w13_halves: If True, swap W13 halves from [Up, Gate] to [Gate, Up].
            This is needed for ModelOpt FP8 checkpoints which store weights in
            [Up, Gate] order, while regular FP8 checkpoints store them in [Gate, Up].
    """
    from flashinfer import shuffle_matrix_a

    is_gated = _is_gated(layer)

    w13_weight = cast(torch.Tensor, layer.w13_weight)
    w2_weight = cast(torch.Tensor, layer.w2_weight)
    num_experts, gate_up_dim, hidden = w13_weight.shape

    # Optionally swap W13 halves: [Up, Gate] -> [Gate, Up] (only for gated)
    if swap_w13_halves and is_gated:
        inter = gate_up_dim // 2
        w13_weight = (
            w13_weight.reshape(num_experts, 2, inter, hidden)
            .flip(dims=[1])
            .reshape(num_experts, gate_up_dim, hidden)
        )

    # Pad for kernel alignment (non-gated needs 128, gated needs 16)
    min_alignment = 16 if is_gated else 128
    w13_weight, w2_weight, _ = _align_fp8_moe_weights(
        w13_weight, w2_weight, is_gated, min_alignment
    )
    num_experts, gate_up_dim, hidden = w13_weight.shape

    epilogue_tile_m = 128

    if is_gated:
        from flashinfer import reorder_rows_for_gated_act_gemm

        w13_interleaved_list = [
            reorder_rows_for_gated_act_gemm(w13_weight[i]) for i in range(num_experts)
        ]
        w13_processed: torch.Tensor = torch.stack(w13_interleaved_list).reshape(
            num_experts, gate_up_dim, hidden
        )
    else:
        w13_processed = w13_weight

    # Shuffle weights for transposed MMA output (both W13, W2)
    w13_shuffled = [
        shuffle_matrix_a(w13_processed[i].view(torch.uint8), epilogue_tile_m)
        for i in range(num_experts)
    ]
    w2_shuffled = [
        shuffle_matrix_a(w2_weight[i].view(torch.uint8), epilogue_tile_m)
        for i in range(num_experts)
    ]

    layer.w13_weight = Parameter(
        torch.stack(w13_shuffled).view(torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.w2_weight = Parameter(
        torch.stack(w2_shuffled).view(torch.float8_e4m3fn),
        requires_grad=False,
    )

    # Precompute and register per-expert output scaling factors for FI MoE.
    # Note: w13_input_scale and w2_input_scale are scalar Parameters post-reduction.
    assert hasattr(layer, "w13_input_scale") and layer.w13_input_scale is not None
    assert hasattr(layer, "w2_input_scale") and layer.w2_input_scale is not None
    assert hasattr(layer, "w13_weight_scale") and layer.w13_weight_scale is not None
    assert hasattr(layer, "w2_weight_scale") and layer.w2_weight_scale is not None

    input_scale = cast(torch.Tensor, layer.w13_input_scale).to(torch.float32)
    activation_scale = cast(torch.Tensor, layer.w2_input_scale).to(torch.float32)
    w13_weight_scale = cast(torch.Tensor, layer.w13_weight_scale).to(torch.float32)
    w2_weight_scale = cast(torch.Tensor, layer.w2_weight_scale).to(torch.float32)

    # For gated (SwiGLU): g1_alphas = w1_scale * a1_scale, g1_scale_c = g1_alphas / a2_scale
    # For non-gated (Relu2): g1_scale_c = 1 / a2_scale (no gate dequant contribution)
    if is_gated:
        output1_scales_scalar = (
            w13_weight_scale * input_scale * (1.0 / activation_scale)
        )
    else:
        output1_scales_scalar = torch.ones_like(w13_weight_scale) * (
            1.0 / activation_scale
        )
    output1_scales_gate_scalar = w13_weight_scale * input_scale
    output2_scales_scalar = activation_scale * w2_weight_scale

    layer.output1_scales_scalar = Parameter(output1_scales_scalar, requires_grad=False)
    layer.output1_scales_gate_scalar = Parameter(
        output1_scales_gate_scalar, requires_grad=False
    )
    layer.output2_scales_scalar = Parameter(output2_scales_scalar, requires_grad=False)


def _align_mxfp8_moe_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    is_gated: bool,
    min_alignment: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pad intermediate size so FlashInfer TRTLLM MXFP8 kernels' alignment holds.

    Returns (w13, w13_scale, w2, w2_scale, padded_intermediate).
    """
    num_experts, hidden_size, intermediate = w2.shape

    padded_intermediate = round_up_to_multiple(intermediate, min_alignment)
    if padded_intermediate == intermediate:
        return w13, w13_scale, w2, w2_scale, intermediate

    logger.info(
        "MXFP8 MoE: padding intermediate size from %d to %d (alignment=%d)",
        intermediate,
        padded_intermediate,
        min_alignment,
    )

    up_mult = 2 if is_gated else 1
    padded_gate_up = up_mult * padded_intermediate

    padded_w13 = w13.new_zeros((num_experts, padded_gate_up, w13.shape[2]))
    padded_w13[:, : w13.shape[1], :] = w13

    padded_w2 = w2.new_zeros((num_experts, hidden_size, padded_intermediate))
    padded_w2[:, :, :intermediate] = w2

    padded_w13_scale = w13_scale.new_zeros(
        (num_experts, padded_gate_up, w13_scale.shape[2])
    )
    padded_w13_scale[:, : w13_scale.shape[1], :] = w13_scale

    # Scale's last dim tracks intermediate / block_size (MXFP8 block_size = 32)
    scale_block_k = intermediate // w2_scale.shape[2] if w2_scale.shape[2] > 0 else 32
    padded_w2_scale = w2_scale.new_zeros(
        (num_experts, hidden_size, padded_intermediate // scale_block_k)
    )
    padded_w2_scale[:, :, : w2_scale.shape[2]] = w2_scale

    return padded_w13, padded_w13_scale, padded_w2, padded_w2_scale, padded_intermediate


def align_mxfp8_moe_weights_for_flashinfer_trtllm(layer: Module) -> None:
    """Prepare MXFP8 MoE weights/scales for FlashInfer TRT-LLM kernels."""
    from flashinfer import block_scale_interleave
    from flashinfer.fused_moe.core import (
        get_reorder_rows_for_gated_act_gemm_row_indices,
    )
    from flashinfer.utils import (
        get_shuffle_matrix_a_row_indices,
        get_shuffle_matrix_sf_a_row_indices,
    )

    is_gated = _is_gated(layer)

    w13_weight = cast(torch.Tensor, layer.w13_weight).contiguous()
    w2_weight = cast(torch.Tensor, layer.w2_weight).contiguous()
    w13_scale = cast(torch.Tensor, layer.w13_weight_scale_inv).contiguous()
    w2_scale = cast(torch.Tensor, layer.w2_weight_scale_inv).contiguous()

    assert w13_scale.dtype == torch.uint8
    assert w2_scale.dtype == torch.uint8

    if not is_gated:
        intermediate = w2_weight.shape[2]
        w13_weight = w13_weight[:, :intermediate, :].contiguous()
        w13_scale = w13_scale[:, :intermediate, :].contiguous()

    # Pad for kernel alignment (non-gated needs 128, gated needs 16)
    min_alignment = 16 if is_gated else 128
    w13_weight, w13_scale, w2_weight, w2_scale, _ = _align_mxfp8_moe_weights(
        w13_weight, w13_scale, w2_weight, w2_scale, is_gated, min_alignment
    )

    num_experts, gate_up_dim, _ = w13_weight.shape
    _, hidden_size, _ = w2_weight.shape
    epilogue_tile_m = 128

    # Reuse precomputed row-index transforms whenever shape/device are unchanged.
    w13_weight_u8 = w13_weight.view(torch.uint8)
    w2_weight_u8 = w2_weight.view(torch.uint8)
    cache_key = (
        gate_up_dim,
        hidden_size,
        w2_weight.shape[-1],
        w13_scale.shape[-1],
        w2_scale.shape[-1],
        epilogue_tile_m,
        (w13_weight.device.type, w13_weight.device.index),
        (w2_weight.device.type, w2_weight.device.index),
        (w13_scale.device.type, w13_scale.device.index),
        (w2_scale.device.type, w2_scale.device.index),
    )
    cache = _flashinfer_trtllm_shuffle_row_indices_cache_mxfp8.get(cache_key)
    if cache is None:
        if is_gated:
            reorder_row_indices = get_reorder_rows_for_gated_act_gemm_row_indices(
                w13_weight_u8[0]
            ).to(w13_weight.device)
        else:
            reorder_row_indices = torch.arange(
                gate_up_dim, device=w13_weight.device, dtype=torch.long
            )
        w13_shuffle_row_indices = get_shuffle_matrix_a_row_indices(
            w13_weight_u8[0], epilogue_tile_m
        ).to(w13_weight.device)
        w2_shuffle_row_indices = get_shuffle_matrix_a_row_indices(
            w2_weight_u8[0], epilogue_tile_m
        ).to(w2_weight.device)
        w13_scale_shuffle_row_indices = get_shuffle_matrix_sf_a_row_indices(
            w13_scale[0].reshape(gate_up_dim, -1), epilogue_tile_m
        ).to(w13_scale.device)
        w2_scale_shuffle_row_indices = get_shuffle_matrix_sf_a_row_indices(
            w2_scale[0].reshape(hidden_size, -1), epilogue_tile_m
        ).to(w2_scale.device)
        cache = {
            "reorder_row_indices": reorder_row_indices,
            "w13_shuffle_row_indices": w13_shuffle_row_indices,
            "w2_shuffle_row_indices": w2_shuffle_row_indices,
            "w13_scale_shuffle_row_indices": w13_scale_shuffle_row_indices,
            "w2_scale_shuffle_row_indices": w2_scale_shuffle_row_indices,
        }
        _flashinfer_trtllm_shuffle_row_indices_cache_mxfp8[cache_key] = cache

    reorder_row_indices = cache["reorder_row_indices"]
    w13_shuffle_row_indices = cache["w13_shuffle_row_indices"]
    w2_shuffle_row_indices = cache["w2_shuffle_row_indices"]
    w13_scale_shuffle_row_indices = cache["w13_scale_shuffle_row_indices"]
    w2_scale_shuffle_row_indices = cache["w2_scale_shuffle_row_indices"]

    w13_shuffled_u8 = torch.empty_like(w13_weight_u8)
    w2_shuffled_u8 = torch.empty_like(w2_weight_u8)
    w13_scale_shuffled = torch.empty_like(w13_scale)
    w2_scale_shuffled = torch.empty_like(w2_scale)

    for i in range(num_experts):
        w13_interleaved_u8 = w13_weight_u8[i].index_select(0, reorder_row_indices)
        w13_scale_interleaved = w13_scale[i].index_select(0, reorder_row_indices)

        w13_shuffled_u8[i].copy_(
            w13_interleaved_u8.index_select(0, w13_shuffle_row_indices)
        )
        w2_shuffled_u8[i].copy_(w2_weight_u8[i].index_select(0, w2_shuffle_row_indices))

        w13_scale_linear = w13_scale_interleaved.reshape(gate_up_dim, -1)
        w13_scale_shuffled[i].copy_(
            block_scale_interleave(
                w13_scale_linear.index_select(0, w13_scale_shuffle_row_indices)
            ).reshape_as(w13_scale_shuffled[i])
        )

        w2_scale_linear = w2_scale[i].reshape(hidden_size, -1)
        w2_scale_shuffled[i].copy_(
            block_scale_interleave(
                w2_scale_linear.index_select(0, w2_scale_shuffle_row_indices)
            ).reshape_as(w2_scale_shuffled[i])
        )

    # Keep parameter identities stable for CUDA graph capture reuse.
    copy_or_rebind_param(layer, "w13_weight", w13_shuffled_u8.view(torch.float8_e4m3fn))
    copy_or_rebind_param(layer, "w2_weight", w2_shuffled_u8.view(torch.float8_e4m3fn))
    copy_or_rebind_param(
        layer,
        "w13_weight_scale_inv",
        w13_scale_shuffled.contiguous(),
    )
    copy_or_rebind_param(
        layer,
        "w2_weight_scale_inv",
        w2_scale_shuffled.contiguous(),
    )
    layer.w13_weight_scale_inv.format_ue8m0 = True
    layer.w2_weight_scale_inv.format_ue8m0 = True


def _align_fp4_moe_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    is_gated: bool,
    intermediate_alignment: int = 16,
    hidden_alignment: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Zero-pad intermediate and hidden sizes to the TRT-LLM FP4 kernel alignments.

    Intermediate padding is transparent to callers. Hidden padding (K of GEMM1,
    N of GEMM2) also needs the activations padded and the output sliced at runtime.

    Returns (w13, w13_scale, w2, w2_scale, padded_intermediate, padded_hidden).
    """
    num_experts, hidden_size, intermediate_packed = w2.shape
    intermediate = intermediate_packed * 2  # FP4 packs 2 values per byte

    padded_intermediate = round_up_to_multiple(intermediate, intermediate_alignment)
    padded_hidden = round_up_to_multiple(hidden_size, hidden_alignment)
    if padded_intermediate == intermediate and padded_hidden == hidden_size:
        return w13, w13_scale, w2, w2_scale, intermediate, hidden_size

    logger.info(
        "FP4 MoE: padding (intermediate, hidden) from (%d, %d) to (%d, %d)",
        intermediate,
        hidden_size,
        padded_intermediate,
        padded_hidden,
    )

    up_mult = 2 if is_gated else 1
    padded_gate_up = up_mult * padded_intermediate

    # w13: [E, gate_up, hidden // 2], scale [E, gate_up, hidden // 16]
    padded_w13 = w13.new_zeros((num_experts, padded_gate_up, padded_hidden // 2))
    padded_w13[:, : w13.shape[1], : w13.shape[2]] = w13

    padded_w13_scale = w13_scale.new_zeros(
        (num_experts, padded_gate_up, padded_hidden // 16)
    )
    padded_w13_scale[:, : w13_scale.shape[1], : w13_scale.shape[2]] = w13_scale

    # w2: [E, hidden, intermediate // 2], scale [E, hidden, intermediate // 16]
    padded_w2 = w2.new_zeros((num_experts, padded_hidden, padded_intermediate // 2))
    padded_w2[:, :hidden_size, : w2.shape[2]] = w2

    padded_w2_scale = w2_scale.new_zeros(
        (num_experts, padded_hidden, padded_intermediate // 16)
    )
    padded_w2_scale[:, :hidden_size, : w2_scale.shape[2]] = w2_scale

    return (
        padded_w13,
        padded_w13_scale,
        padded_w2,
        padded_w2_scale,
        padded_intermediate,
        padded_hidden,
    )


def _compute_g1_scale_c(
    w2_input_scale_quant: torch.Tensor,
    g1_alphas: torch.Tensor,
    g1_alphas_up: torch.Tensor,
    is_gated: bool,
    activation: Optional[str] = None,
) -> torch.Tensor:
    """TRT-LLM GEMM1-output scale for the up (w3) half.

    TRT-LLM dequantizes the two halves of the fused GEMM1 separately: g1_alphas
    covers the gate half, this scalar the up half (hence g1_alphas_up). The
    1/a2_scale factor (w2_input_scale_quant) requantizes GEMM2's input. A shared
    scale passes g1_alphas as g1_alphas_up and recovers the single-scale value;
    non-gated (Relu2) has no gate half, so it is just 1/a2_scale per expert.
    """
    if activation == "situ":
        # SiTU consumes both GEMM1 scales before tanh; scale_c carries only
        # the GEMM2 input requantization factor.
        num_experts = g1_alphas.shape[0]
        return w2_input_scale_quant.to(torch.float32).expand(num_experts).contiguous()
    if is_gated:
        return (w2_input_scale_quant * g1_alphas_up).to(torch.float32)
    num_experts = g1_alphas.shape[0]
    return w2_input_scale_quant.to(torch.float32).expand(num_experts).contiguous()


def trtllm_nvfp4_hidden_alignment(
    use_per_token_activation: bool, is_gated: bool
) -> int:
    """Hidden-dim alignment required by the TRT-LLM NVFP4 MoE cubins.

    The per-token (dynamic activation scale) non-gated variant ships far fewer
    tile configs than the static one. At Nemotron's hidden size 2688 it runs
    but produces garbage (GSM8K ~0.02 on FlashInfer 0.7.0.post1), while a
    512-aligned hidden size is correct. Every other variant runs unpadded.
    """
    if use_per_token_activation and not is_gated:
        return 512
    return 1


def align_fp4_moe_weights_for_flashinfer_trtllm(
    layer: Module, hidden_alignment: int = 1
) -> None:
    """Prepare FP4 MoE weights/scales for FlashInfer TRT-LLM kernels.

    This function handles the weight transformation needed for FP4 TRTLLM MoE:
    - Pads intermediate dimension for kernel alignment constraints
    - Pads hidden dimension to `hidden_alignment` and records the padded size
      on `layer.trtllm_padded_hidden_size` (None when unpadded)
    - Reorders weights for gated activation GEMM
    - Shuffles weights and scales for transposed MMA output
    - Computes the output scale factors
    """
    from sglang.srt.layers.quantization.utils import (
        prepare_static_weights_for_trtllm_fp4_moe,
    )

    w13_weight = cast(torch.Tensor, layer.w13_weight)
    w2_weight = cast(torch.Tensor, layer.w2_weight)
    w13_weight_scale = cast(torch.Tensor, layer.w13_weight_scale)
    w2_weight_scale = cast(torch.Tensor, layer.w2_weight_scale)

    is_gated = layer.moe_runner_config.is_gated
    hidden_size = w2_weight.shape[1]

    # Pad for kernel alignment before shuffle/reorder
    (
        w13_weight,
        w13_weight_scale,
        w2_weight,
        w2_weight_scale,
        intermediate_size,
        padded_hidden_size,
    ) = _align_fp4_moe_weights(
        w13_weight,
        w13_weight_scale,
        w2_weight,
        w2_weight_scale,
        is_gated=is_gated,
        intermediate_alignment=16 if is_gated else 128,
        hidden_alignment=hidden_alignment,
    )
    layer.trtllm_padded_hidden_size = (
        padded_hidden_size if padded_hidden_size != hidden_size else None
    )

    (
        gemm1_weights_fp4_shuffled,
        gemm1_scales_fp4_shuffled,
        gemm2_weights_fp4_shuffled,
        gemm2_scales_fp4_shuffled,
    ) = prepare_static_weights_for_trtllm_fp4_moe(
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        w2_weight.size(-2),  # hidden_size
        intermediate_size,  # padded intermediate_size
        w13_weight.size(0),  # num_experts
        is_gated=is_gated,
    )

    # Set flashinfer parameters in-place
    copy_or_rebind_param(layer, "w13_weight", gemm1_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(layer, "w2_weight", gemm2_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(
        layer, "w13_weight_scale", gemm1_scales_fp4_shuffled.contiguous()
    )
    copy_or_rebind_param(
        layer, "w2_weight_scale", gemm2_scales_fp4_shuffled.contiguous()
    )

    # Extra GEMM1-output scalar that TRT-LLM needs (up-half dequant).
    w2_input_scale_quant = cast(torch.Tensor, layer.w2_input_scale_quant)
    g1_alphas = cast(torch.Tensor, layer.g1_alphas)
    g1_alphas_up = cast(torch.Tensor, getattr(layer, "g1_alphas_up", g1_alphas))
    g1_scale_c = _compute_g1_scale_c(
        w2_input_scale_quant,
        g1_alphas,
        g1_alphas_up,
        layer.moe_runner_config.is_gated,
        activation=layer.moe_runner_config.activation,
    )
    copy_or_rebind_param(layer, "g1_scale_c", g1_scale_c)

    # Update intermediate_size_per_partition to reflect any padding applied
    layer.intermediate_size_per_partition = intermediate_size


def get_activation_type(activation: str, is_gated: bool = True) -> int:
    """Map SGLang activation string to FlashInfer ActivationType int value."""
    from flashinfer.fused_moe.core import ActivationType

    if is_gated:
        _ACTIVATION_STR_TO_TYPE = {
            "silu": ActivationType.Swiglu,
            "gelu": ActivationType.Geglu,
            "situ": ActivationType.Situ,
        }
    else:
        _ACTIVATION_STR_TO_TYPE = {
            "silu": ActivationType.Silu,
            "gelu": ActivationType.Gelu,
            "relu2": ActivationType.Relu2,
        }
    act = _ACTIVATION_STR_TO_TYPE.get(activation)
    if act is None:
        raise ValueError(
            f"Unsupported activation '{activation}' for TRTLLM MoE "
            f"(is_gated={is_gated}). "
            f"Expected one of {list(_ACTIVATION_STR_TO_TYPE.keys())}."
        )
    return act.value


@dataclass
class FlashInferTrtllmFp8MoeQuantInfo(MoeQuantInfo):
    """Quantization payload consumed by FlashInfer TRT-LLM FP8 MoE kernels."""

    # Weights
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor

    # Expert-parallel metadata
    global_num_experts: int
    local_expert_offset: int
    local_num_experts: int
    intermediate_size: int

    routing_method_type: int

    # Block-quant path
    block_quant: bool
    use_mxfp8: bool = False
    weight_block_k: int | None = None
    w13_weight_scale_inv: torch.Tensor | None = None
    w2_weight_scale_inv: torch.Tensor | None = None
    gemm1_alpha: torch.Tensor | None = None
    gemm1_beta: torch.Tensor | None = None
    gemm1_clamp_limit: torch.Tensor | None = None

    # Per-tensor path
    w13_input_scale: torch.Tensor | None = None
    output1_scales_scalar: torch.Tensor | None = None
    output1_scales_gate_scalar: torch.Tensor | None = None
    output2_scales_scalar: torch.Tensor | None = None
    use_routing_scales_on_input: bool = False

    # Activation type (None = kernel default / Swiglu)
    activation_type: int | None = None


def _run_fp8_per_tensor_scale_moe(
    hidden_states: torch.Tensor,
    topk_output,
    quant_info: FlashInferTrtllmFp8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    use_routed_topk: bool,
) -> torch.Tensor:
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import RoutingMethodType

    assert quant_info.w13_input_scale is not None
    assert quant_info.output1_scales_scalar is not None
    assert quant_info.output1_scales_gate_scalar is not None
    assert quant_info.output2_scales_scalar is not None
    a_q, _ = scaled_fp8_quant(hidden_states, quant_info.w13_input_scale)
    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        output = torch.empty(
            hidden_states.shape[0],
            hidden_states.shape[1],
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )

    common = dict(
        hidden_states=a_q,
        gemm1_weights=quant_info.w13_weight,
        output1_scales_scalar=quant_info.output1_scales_scalar,
        output1_scales_gate_scalar=quant_info.output1_scales_gate_scalar,
        gemm2_weights=quant_info.w2_weight,
        output2_scales_scalar=quant_info.output2_scales_scalar,
        num_experts=quant_info.global_num_experts,
        intermediate_size=int(quant_info.w2_weight.shape[2]),
        local_expert_offset=quant_info.local_expert_offset,
        local_num_experts=quant_info.local_num_experts,
        routed_scaling_factor=(
            runner_config.routed_scaling_factor
            if runner_config.routed_scaling_factor is not None
            else 1.0
        ),
        tune_max_num_tokens=_l17_tune(a_q.shape[0], "site1"),
        activation_type=quant_info.activation_type,
    )
    if use_routed_topk:
        routing = _get_routing_for_flashinfer_routed(
            topk_output, promote_half_scores=True
        )
        ids, weights = routing if isinstance(routing, tuple) else (routing, None)
        trtllm_fp8_per_tensor_scale_routed_moe_out_wrapper(
            topk_ids=ids,
            topk_weights=weights,
            output=output,
            top_k=_routing_top_k(routing),
            # Llama4's native FP8 body also consumes route scores as token scales.
            routing_method_type=(
                RoutingMethodType.Llama4
                if quant_info.routing_method_type == RoutingMethodType.Llama4
                else RoutingMethodType.TopK
            ),
            **common,
        )
    else:
        assert TopKOutputChecker.format_is_bypassed(topk_output)
        config = topk_output.topk_config
        result = trtllm_fp8_per_tensor_scale_moe_wrapper(
            routing_logits=topk_output.router_logits.to(torch.bfloat16),
            routing_bias=config.correction_bias,
            top_k=config.top_k,
            n_group=config.num_expert_group,
            topk_group=config.topk_group,
            use_routing_scales_on_input=False,
            routing_method_type=quant_info.routing_method_type,
            **common,
        )
        output.copy_(result)
    return output


# SGLANG_K46_MTP_FP8_TACTIC="tile_n,config" (default off): the DeepSeek-FP8 block-scale MoE (the MTP layer's)
# runs that FlashInfer tactic at >= SGLANG_K46_MTP_FP8_MIN_TOKENS tokens (default 16000, the 16K draft-extend
# bucket) instead of the untuned default; any other size, or a tactic not valid there, keeps the tuner's choice.
# Every valid tactic at 4K-16K tokens was bit-equal to the default.
_K46_MTP_FP8_TACTIC = os.environ.get("SGLANG_K46_MTP_FP8_TACTIC", "").strip()
_K46_MTP_FP8_MIN_TOKENS = int(os.environ.get("SGLANG_K46_MTP_FP8_MIN_TOKENS", "16000"))
_K46_FP8_OP = "flashinfer::trtllm_fp8_block_scale_moe"
_K46_HOOK = [False]


def _k46_install_fp8_tactic() -> None:
    if _K46_HOOK[0] or not _K46_MTP_FP8_TACTIC:
        return
    _K46_HOOK[0] = True
    import flashinfer.autotuner as fi_autotuner

    want = tuple(int(v) for v in _K46_MTP_FP8_TACTIC.split(","))
    original = fi_autotuner.AutoTuner.choose_one
    logged = set()

    def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
        if custom_op == _K46_FP8_OP and len(runners) == 1:
            try:
                tokens = int(inputs[4].shape[0])  # MoeRunnerInputs order: hidden_states is index 4
            except Exception:  # noqa: BLE001 - unknown layout: keep the tuner's choice
                tokens = -1
            if tokens >= _K46_MTP_FP8_MIN_TOKENS:
                for tactic in runners[0].get_valid_tactics(inputs, None):
                    try:
                        same = tuple(int(v) for v in tactic) == want
                    except TypeError:
                        same = False
                    if same:
                        if tokens not in logged:
                            logged.add(tokens)
                            logger.info("K46 MTP FP8 MoE tactic %s at %d tokens", want, tokens)
                        return runners[0], tactic
        return original(self, custom_op, runners, tuning_config, inputs, **kwargs)

    fi_autotuner.AutoTuner.choose_one = choose_one
    logger.info("K46 MTP FP8 MoE tactic pin on: %s at >= %d tokens", want, _K46_MTP_FP8_MIN_TOKENS)



# L17 (default off): SGLANG_Q38_L17_MOE_LOG=1 logs rows / tune_max_num_tokens / chosen tactic of every FlashInfer MoE call;
# SGLANG_Q38_L17_TUNE_FIX selects how tune_max_num_tokens is derived (see lanes/L17/NOTES.md).
_L17_LOG = os.environ.get("SGLANG_Q38_L17_MOE_LOG", "") == "1"
_L17_FIX = os.environ.get("SGLANG_Q38_L17_TUNE_FIX", "").strip()
# SGLANG_Q38_MOE_DEFAULT_TACTIC="fp8_block:1024": FlashInfer ops whose name contains the key use the C++ default
# tactic (-1) instead of the autotune-cache tactic when the row count is <= the limit.
_L17_DEF = [(kv.split(":")[0], int(kv.split(":")[1])) for kv in os.environ.get("SGLANG_Q38_MOE_DEFAULT_TACTIC", "").split(",") if kv]
_L17_SEEN = set()
_L17_HOOK = [False]


def _l17_tune(rows, site):
    tune = next_power_of_2(rows)
    if _L17_FIX:
        tune = _l17_apply_fix(rows, tune)
    if _L17_LOG or _L17_DEF:
        _l17_install()
    if _L17_LOG:
        k = (site, rows, tune)
        if k not in _L17_SEEN:
            _L17_SEEN.add(k)
            logger.info("L17 CALL %s rows=%d tune_max=%d (default %d)", site, rows, tune, next_power_of_2(rows))
    return tune


def _l17_apply_fix(rows, tune):
    return tune


def _l17_install():
    if _L17_HOOK[0]:
        return
    _L17_HOOK[0] = True
    import flashinfer.autotuner as fa

    orig = fa.AutoTuner.choose_one

    def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
        res = None
        if _L17_DEF and len(runners) == 1 and not getattr(self, "is_tuning_mode", False):
            for key, lim in _L17_DEF:
                if key in custom_op and int(inputs[0].shape[0]) <= lim:
                    res = (runners[0], -1)
        if res is None:
            res = orig(self, custom_op, runners, tuning_config, inputs, **kwargs)
        try:
            if _L17_LOG and "moe" in custom_op:
                shp = tuple(tuple(t.shape) for t in inputs if hasattr(t, "shape"))[:6]
                spec = tuning_config.dynamic_tensor_specs[0]
                gb = spec.gen_tuning_buckets
                gb = tuple(gb) if not callable(gb) else "callable"
                m = inputs[spec.input_idx[0]].shape[spec.dim_idx[0]]
                mb = spec.map_to_tuning_buckets(int(m))
                k = (custom_op, shp, getattr(self, "is_tuning_mode", None), str(res[1]))
                if k not in _L17_SEEN:
                    _L17_SEEN.add(k)
                    logger.info(
                        "L17 CHOOSE %s tuning=%s in0=%s m=%d bucket=%s buckets=%s -> runner=%s tactic=%s",
                        custom_op, getattr(self, "is_tuning_mode", None), shp[:3], m, mb,
                        (gb if gb == "callable" else (gb[:3], gb[-3:], len(gb))),
                        type(res[0]).__name__, res[1],
                    )
        except Exception as e:  # noqa: BLE001
            logger.info("L17 CHOOSE hook error %r", e)
        return res

    fa.AutoTuner.choose_one = choose_one
    logger.info("L17 choose_one hook on")


def fused_experts_none_to_flashinfer_trtllm_fp8(
    dispatch_output: StandardDispatchOutput | FlashinferDispatchOutput,
    quant_info: FlashInferTrtllmFp8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    use_routed_topk: bool = False,
) -> StandardCombineInput:
    from flashinfer.fused_moe import Fp8QuantizationType

    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import RoutingMethodType

    if _K46_MTP_FP8_TACTIC:
        _k46_install_fp8_tactic()

    _SUPPORTED_FP8_ACTIVATIONS = {"silu", "relu2"}
    assert runner_config.activation in _SUPPORTED_FP8_ACTIVATIONS, (
        f"Only {_SUPPORTED_FP8_ACTIVATIONS} are supported for FP8 MoE, "
        f"got '{runner_config.activation}'."
    )
    assert not runner_config.no_combine, "no_combine is not supported for flashinfer."

    hidden_states = dispatch_output.hidden_states
    output_dtype = (
        dispatch_output.output_dtype
        if isinstance(dispatch_output, FlashinferDispatchOutput)
        else hidden_states.dtype
    )
    topk_output = dispatch_output.topk_output
    if TopKOutputChecker.format_is_bypassed(topk_output) and (
        topk_output.num_token_non_padded is not None
        or topk_output.expert_location_dispatch_info is not None
    ):
        topk_output = topk_output.to_standard()
    materialized_topk = not use_routed_topk and TopKOutputChecker.format_is_standard(
        topk_output
    )
    use_routed_topk |= materialized_topk
    if TopKOutputChecker.format_is_bypassed(topk_output):
        router_logits = topk_output.router_logits
        topk_config = topk_output.topk_config
        correction_bias = topk_config.correction_bias
    else:
        router_logits = None
        topk_config = None
        correction_bias = None

    routing_method_type = (
        RoutingMethodType.TopK if materialized_topk else quant_info.routing_method_type
    )
    fp8_quantization_type = (
        Fp8QuantizationType.MxFp8
        if quant_info.use_mxfp8
        else Fp8QuantizationType.DeepSeekFp8
    )
    use_shuffled_weight = quant_info.use_mxfp8
    defer_finalize = _deferred_finalize_enabled.get()
    if defer_finalize and not quant_info.block_quant:
        raise RuntimeError("FP8 deferred finalize requires block quantization")

    if quant_info.block_quant:
        assert quant_info.weight_block_k is not None
        assert quant_info.w13_weight_scale_inv is not None
        assert quant_info.w2_weight_scale_inv is not None

        if quant_info.use_mxfp8:
            assert quant_info.weight_block_k == 32
            if dispatch_output.hidden_states_scale is not None:
                a_q = hidden_states
                a_sf_t = dispatch_output.hidden_states_scale
                a_sf_t = a_sf_t.reshape(hidden_states.shape[0], -1).contiguous()
            else:
                from sglang.srt.layers.quantization.fp8_utils import (
                    flashinfer_mxfp8_quantize,
                )

                a_q, a_sf = flashinfer_mxfp8_quantize(hidden_states, False)
                # FlashInfer TRT-LLM MxFP8 expects token-major activation scales:
                # [num_tokens, hidden_size // 32] (no transpose).
                a_sf_t = (
                    a_sf.view(torch.uint8)
                    .reshape(hidden_states.shape[0], -1)
                    .contiguous()
                )
            assert a_q.dtype == torch.float8_e4m3fn
            assert a_sf_t.dtype == torch.uint8
            assert a_sf_t.shape[1] == hidden_states.shape[1] // 32
        else:
            a_q, a_sf = per_token_group_quant_fp8(
                hidden_states, quant_info.weight_block_k, column_major_scales=True
            )
            a_sf_t = a_sf.t()

        symm_output = None
        if not defer_finalize:
            # The deferred path returns FlashInfer's permuted/padded GEMM2
            # materialization and must not allocate the ordinary final output.
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                symm_output = torch.empty(
                    hidden_states.shape[0],
                    hidden_states.shape[1],
                    dtype=output_dtype,
                    device=hidden_states.device,
                )

        # Move kernel call outside context manager to avoid graph breaks
        # during torch.compile for piecewise cuda graph.
        # Use custom op wrapper for torch.compile compatibility.
        if use_routed_topk:
            routing = _get_routing_for_flashinfer_routed(
                topk_output, promote_half_scores=True
            )
            routed_top_k = _routing_top_k(routing)
            topk_ids, topk_weights = (
                routing if isinstance(routing, tuple) else (routing, None)
            )

            routed_kwargs = dict(
                routing_bias=None,
                hidden_states=a_q,
                hidden_states_scale=a_sf_t,
                gemm1_weights=quant_info.w13_weight,
                gemm1_weights_scale=quant_info.w13_weight_scale_inv,
                gemm1_alpha=quant_info.gemm1_alpha,
                gemm1_beta=quant_info.gemm1_beta,
                gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
                gemm2_weights=quant_info.w2_weight,
                gemm2_weights_scale=quant_info.w2_weight_scale_inv,
                num_experts=quant_info.global_num_experts,
                top_k=routed_top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=quant_info.intermediate_size,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=quant_info.local_num_experts,
                routed_scaling_factor=(
                    runner_config.routed_scaling_factor
                    if runner_config.routed_scaling_factor is not None
                    else 1.0
                ),
                routing_method_type=(
                    RoutingMethodType.TopK
                    if routing_method_type == RoutingMethodType.DeepSeekV3
                    else routing_method_type
                ),
                use_shuffled_weight=use_shuffled_weight,
                tune_max_num_tokens=_l17_tune(a_q.shape[0], "site2"),
            )
            if defer_finalize:
                from flashinfer.fused_moe import trtllm_fp8_block_scale_routed_moe

                deferred_kwargs = dict(
                    **routed_kwargs,
                    topk_ids=routing,
                    do_finalize=False,
                    fp8_quantization_type=fp8_quantization_type,
                    enable_pdl=a_q.shape[0] <= _TRTLLM_MOE_PDL_MAX_TOKENS,
                )
                if quant_info.activation_type is not None:
                    from flashinfer.fused_moe.core import ActivationType

                    deferred_kwargs["activation_type"] = ActivationType(
                        quant_info.activation_type
                    )
                output = _make_deferred_finalize_output(
                    trtllm_fp8_block_scale_routed_moe(**deferred_kwargs),
                    top_k=routed_top_k,
                )
            else:
                trtllm_fp8_block_scale_routed_moe_out_wrapper(
                    **routed_kwargs,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    output=symm_output,
                    fp8_quantization_type=int(fp8_quantization_type),
                    activation_type=quant_info.activation_type,
                    **(
                        {"enable_pdl": trtllm_moe_enable_pdl(a_q.shape[0])}
                        if get_parallel().tp_size == 1 else {}
                    ),
                )
                output = cast(torch.Tensor, symm_output)
        else:
            assert TopKOutputChecker.format_is_bypassed(topk_output)
            common_kwargs = dict(
                routing_logits=router_logits,
                routing_bias=correction_bias,
                hidden_states=a_q,
                hidden_states_scale=a_sf_t,
                gemm1_weights=quant_info.w13_weight,
                gemm1_weights_scale=quant_info.w13_weight_scale_inv,
                gemm1_alpha=quant_info.gemm1_alpha,
                gemm1_beta=quant_info.gemm1_beta,
                gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
                gemm2_weights=quant_info.w2_weight,
                gemm2_weights_scale=quant_info.w2_weight_scale_inv,
                num_experts=quant_info.global_num_experts,
                top_k=topk_config.top_k,
                n_group=topk_config.num_expert_group,
                topk_group=topk_config.topk_group,
                intermediate_size=quant_info.intermediate_size,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=quant_info.local_num_experts,
                routed_scaling_factor=(
                    runner_config.routed_scaling_factor
                    if runner_config.routed_scaling_factor is not None
                    else 1.0
                ),
                routing_method_type=routing_method_type,
                use_shuffled_weight=use_shuffled_weight,
                tune_max_num_tokens=_l17_tune(a_q.shape[0], "site3"),
            )
            if defer_finalize:
                from flashinfer.fused_moe import trtllm_fp8_block_scale_moe

                deferred_kwargs = dict(
                    **common_kwargs,
                    do_finalize=False,
                    fp8_quantization_type=fp8_quantization_type,
                    enable_pdl=a_q.shape[0] <= _TRTLLM_MOE_PDL_MAX_TOKENS,
                )
                if quant_info.activation_type is not None:
                    from flashinfer.fused_moe.core import ActivationType

                    deferred_kwargs["activation_type"] = ActivationType(
                        quant_info.activation_type
                    )
                output = _make_deferred_finalize_output(
                    trtllm_fp8_block_scale_moe(**deferred_kwargs),
                    top_k=topk_config.top_k,
                )
            else:
                trtllm_fp8_block_scale_moe_out_wrapper(
                    **common_kwargs,
                    output=cast(torch.Tensor, symm_output),
                    fp8_quantization_type=int(fp8_quantization_type),
                    activation_type=quant_info.activation_type,
                    **(
                        {"enable_pdl": trtllm_moe_enable_pdl(a_q.shape[0])}
                        if get_parallel().tp_size == 1 else {}
                    ),
                )
                output = cast(torch.Tensor, symm_output)
    else:
        output = _run_fp8_per_tensor_scale_moe(
            hidden_states, topk_output, quant_info, runner_config, use_routed_topk
        )

    return StandardCombineInput(hidden_states=output)


@dataclass
class FlashInferTrtllmGenMxfp4MoeQuantInfo(MoeQuantInfo):
    """Payload for the SM100 (Blackwell) trtllm-gen MXFP4 MoE path."""

    # Packed MXFP4 weights: uint8, e2m1 x 2.
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    w2_weight_scale: torch.Tensor

    # fp32 per expert. GPT-OSS sets these.
    w13_weight_bias: torch.Tensor
    w2_weight_bias: torch.Tensor
    gemm1_alpha: torch.Tensor
    gemm1_beta: torch.Tensor
    gemm1_clamp_limit: torch.Tensor

    global_num_experts: int
    local_expert_offset: int
    local_num_experts: int
    intermediate_size_per_partition: int

    hidden_size: int
    flashinfer_mxfp4_moe_precision: str
    routing_bias: Optional[torch.Tensor] = None


def _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """SM100 (Blackwell) trtllm-gen MXFP4 fused experts."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    origin_hidden_states_dim = x.shape[-1]
    prepared_packed_topk = None
    if quant_info.flashinfer_mxfp4_moe_precision == "bf16":
        assert x.dtype == torch.bfloat16
        x_quant = x
        x_scale = None
        if quant_info.hidden_size != origin_hidden_states_dim:
            x_quant = torch.nn.functional.pad(
                x_quant,
                (0, quant_info.hidden_size - origin_hidden_states_dim),
                mode="constant",
                value=0.0,
            )
    elif quant_info.flashinfer_mxfp4_moe_precision == "default":
        # Deferred import: mxfp4 dispatches into this module, and the helper
        # stays there so its registered unit test keeps its import path.
        from sglang.srt.layers.quantization.mxfp4 import (
            _prepare_flashinfer_mxfp8_activations,
        )

        x, prepared_packed_topk, x_quant, x_scale = (
            _prepare_flashinfer_mxfp8_activations(x, quant_info.hidden_size)
        )
    else:
        raise NotImplementedError(
            f"Unsupported flashinfer_mxfp4_moe_precision: "
            f"{quant_info.flashinfer_mxfp4_moe_precision}"
        )

    assert x_quant.shape[-1] == quant_info.hidden_size
    is_standard = TopKOutputChecker.format_is_standard(topk_output)
    assert is_standard or TopKOutputChecker.format_is_bypassed(topk_output), (
        f"unsupported topk format: {topk_output.format}"
    )
    if is_standard:
        assert runner_config.activation == "situ", (
            "standard topk output only wired for the situ path"
        )
        top_k = topk_output.topk_ids.shape[1]
        router_logits = None
    else:
        top_k = topk_output.topk_config.top_k
        router_logits = topk_output.router_logits

    num_tokens = x_quant.shape[0]
    from sglang.srt.layers import zero_copy_context

    symm_output = zero_copy_context.get_moe_output_spec(
        torch.Size((num_tokens, origin_hidden_states_dim)),
        torch.bfloat16,
        x_quant.device,
    )
    if symm_output is None:
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            symm_output = torch.empty(
                num_tokens,
                origin_hidden_states_dim,
                dtype=torch.bfloat16,
                device=x_quant.device,
            )

    if runner_config.activation == "situ":
        from flashinfer import trtllm_fp4_block_scale_moe
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        from flashinfer.tllm_enums import ActivationType, RoutingMethodType

        if is_standard:
            routing = (
                prepared_packed_topk
                if prepared_packed_topk is not None
                else _get_routing_for_flashinfer_routed(topk_output)
            )
            routed_top_k = _routing_top_k(routing)

            defer_finalize = _deferred_finalize_enabled.get()
            result = trtllm_fp4_block_scale_routed_moe(
                topk_ids=routing,
                routing_bias=None,
                hidden_states=x_quant,
                hidden_states_scale=x_scale,
                gemm1_weights=quant_info.w13_weight,
                gemm1_weights_scale=quant_info.w13_weight_scale,
                gemm1_bias=None,
                gemm1_alpha=quant_info.gemm1_alpha,
                gemm1_beta=quant_info.gemm1_clamp_limit,
                gemm1_clamp_limit=None,
                gemm2_weights=quant_info.w2_weight,
                gemm2_weights_scale=quant_info.w2_weight_scale,
                gemm2_bias=None,
                output1_scale_scalar=None,
                output1_scale_gate_scalar=None,
                output2_scale_scalar=None,
                num_experts=quant_info.global_num_experts,
                top_k=routed_top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=quant_info.intermediate_size_per_partition,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=quant_info.local_num_experts,
                routed_scaling_factor=None,
                routing_method_type=RoutingMethodType.TopK.value,
                activation_type=ActivationType.Situ.value,
                tune_max_num_tokens=_l17_tune(x_quant.shape[0], "site4"),
                output=symm_output,
                do_finalize=not defer_finalize,
                enable_pdl=trtllm_moe_enable_pdl(x_quant.shape[0]),
            )
            if defer_finalize:
                gemm2_out, topk_weights, expanded_idx = result
                result = FlashInferTrtllmDeferredFinalizeOutput(
                    gemm2_out=gemm2_out,
                    expert_weights=topk_weights,
                    expanded_idx_to_permuted_idx=expanded_idx,
                    top_k=routed_top_k,
                )
                return StandardCombineInput(hidden_states=result)
            # The finalized kernel writes to its explicit output argument. Do
            # not propagate the FFI return tensor: some SiTU runner versions
            # return a distinct wrapper/allocation even though symm_output
            # contains the published result. Returning the destination makes
            # the pointer contract explicit for K3's zero-copy latent buffer.
            return StandardCombineInput(hidden_states=symm_output)

        trtllm_fp4_block_scale_moe(
            routing_logits=router_logits.to(torch.bfloat16).contiguous(),
            routing_bias=quant_info.routing_bias,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=quant_info.w13_weight,
            gemm1_weights_scale=quant_info.w13_weight_scale,
            gemm1_bias=None,
            gemm1_alpha=quant_info.gemm1_alpha,
            gemm1_beta=quant_info.gemm1_clamp_limit,
            gemm1_clamp_limit=None,
            gemm2_weights=quant_info.w2_weight,
            gemm2_weights_scale=quant_info.w2_weight_scale,
            gemm2_bias=None,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=quant_info.global_num_experts,
            top_k=top_k,
            n_group=topk_output.topk_config.num_expert_group,
            topk_group=topk_output.topk_config.topk_group,
            intermediate_size=quant_info.intermediate_size_per_partition,
            routed_scaling_factor=(
                topk_output.topk_config.routed_scaling_factor or 1.0
            ),
            routing_method_type=RoutingMethodType.DeepSeekV3.value,
            activation_type=ActivationType.Situ.value,
            norm_topk_prob=topk_output.topk_config.renormalize,
            local_expert_offset=quant_info.local_expert_offset,
            local_num_experts=quant_info.local_num_experts,
            tune_max_num_tokens=_l17_tune(x_quant.shape[0], "site5"),
            output=symm_output,
            enable_pdl=trtllm_moe_enable_pdl(x_quant.shape[0]),
        )
        return StandardCombineInput(hidden_states=symm_output)

    from flashinfer import trtllm_fp4_block_scale_moe

    trtllm_gen_output = trtllm_fp4_block_scale_moe(
        router_logits.to(torch.bfloat16),
        None,  # routing_bias
        x_quant,
        x_scale,
        quant_info.w13_weight,  # uint8 (e2m1 x 2)
        quant_info.w13_weight_scale,  # uint8 (e4m3 x 2)
        quant_info.w13_weight_bias,  # fp32 per expert per channel
        quant_info.gemm1_alpha,  # fp32 per expert
        quant_info.gemm1_beta,  # fp32 per expert
        quant_info.gemm1_clamp_limit,  # fp32 per expert
        quant_info.w2_weight,  # uint8 (e2m1 x 2)
        quant_info.w2_weight_scale,  # ue8m0
        quant_info.w2_weight_bias,  # fp32 per expert per channel
        None,  # output1_scale_scalar
        None,  # output1_scale_gate_scalar
        None,  # output2_scale_scalar
        quant_info.global_num_experts,
        top_k,
        None,  # n_group      # TODO: support n_group
        None,  # topk_group   # TODO: support topk_group
        quant_info.intermediate_size_per_partition,  # padded to multiple of 128
        quant_info.local_expert_offset,
        quant_info.local_num_experts,
        None,  # routed_scaling_factor
        1,  # routing_method_type, renormalize
        True,  # do finalize
        tune_max_num_tokens=_l17_tune(x_quant.shape[0], "site6"),
        output=symm_output,
        enable_pdl=trtllm_moe_enable_pdl(x_quant.shape[0]),
    )[0]
    return StandardCombineInput(hidden_states=trtllm_gen_output)


@dataclass
class FlashInferTrtllmFp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload consumed by FlashInfer TRT-LLM FP4 MoE kernels."""

    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    w2_weight_scale: torch.Tensor

    # Scaling factors
    g1_scale_c: torch.Tensor
    g1_alphas: torch.Tensor
    g2_alphas: torch.Tensor
    w13_input_scale_quant: torch.Tensor

    # Expert-parallel metadata
    global_num_experts: int
    local_expert_offset: int
    local_num_experts: int
    intermediate_size_per_partition: int

    routing_method_type: int
    use_per_token_activation: bool = False
    # Hidden size the weights were zero-padded to; None means unpadded.
    padded_hidden_size: Optional[int] = None

    gemm1_alpha: Optional[torch.Tensor] = None
    gemm1_beta: Optional[torch.Tensor] = None
    gemm1_clamp_limit: Optional[torch.Tensor] = None
    # 1 / FC2 input global scale (the D3 decode MoE, SGLANG_Q38_D3_MOE)
    w2_input_scale_quant: Optional[torch.Tensor] = None
    # nvfp4_cute_prefill.CutePrefillWeights when the layer's experts are in the CuTe-DSL layout
    # (SGLANG_QWEN_MOE_PREFILL_CUTE_RUBIN); the trtllm-gen fields then hold no trtllm-gen weights.
    cute_prefill: Optional[NamedTuple] = None
    # nvfp4_cute_prefill_trtllm.TrtllmLayoutPrefillWeights: CuTe-DSL prefill on these trtllm-gen weights
    # (SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM)
    cute_prefill_trtllm: Optional[NamedTuple] = None


def quantize_hidden_states_fp4(
    hidden_states: torch.Tensor,
    input_scale_quant: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize hidden states to FP4 for TRTLLM MoE.

    Global scale factor is set by ModelOptNvFp4FusedMoEMethod during weight loading.
    Only block scales are computed at runtime for efficiency.

    Returns (packed_fp4_uint8, scale_float8_e4m3fn_runtime)
    """

    # flashinfer.fp4_quantize returns (packed_uint8, scale_fp8)
    # Only the block scales are computed at runtime
    hs_fp4_bytes, hs_sf_bytes = fp4_quantize(
        hidden_states,
        input_scale_quant,
        16,  # sf_vec_size
        False,  # use_ue8m0
        False,  # is_sf_swizzled_layout
    )

    seq_len, hidden_size = hidden_states.shape
    hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
    # TRT-LLM expects hidden state scales shaped as [seq_len, hidden_size // 16]
    hs_sf = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(seq_len, hidden_size // 16)

    return hs_fp4, hs_sf


def _get_fp4_moe_output_buffer(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
    symmetric: bool,
) -> torch.Tensor:
    """Reuse the forward's MoE output buffer when it fits, else allocate one."""
    from sglang.srt.runtime_context import get_forward

    provided = get_forward().moe_output_buffer
    symm_required = symmetric and is_allocation_symmetric()
    if (
        provided is not None
        and provided.shape == (num_tokens, hidden_size)
        and provided.dtype == dtype
        and provided.device == device
        and (
            not symm_required
            or not is_symmetric_memory_enabled()
            or is_tensor_in_symmetric_mempool(provided)
        )
    ):
        return provided
    with use_symmetric_memory(get_parallel().tp_group, disabled=not symm_required):
        return torch.empty(num_tokens, hidden_size, dtype=dtype, device=device)


def fused_experts_none_to_flashinfer_trtllm_fp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferTrtllmFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    use_routed_topk: bool = False,
) -> StandardCombineInput:
    """FlashInfer TRTLLM FP4 MoE forward pass.

    This function handles the FP4 TRTLLM MoE path that was previously in
    ModelOptNvFp4FusedMoEMethod.apply.
    """
    from flashinfer.fused_moe import (
        trtllm_fp4_block_scale_moe,
        trtllm_fp4_block_scale_routed_moe,
    )

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import RoutingMethodType

    _SUPPORTED_FP4_ACTIVATIONS = {"silu", "relu2", "gelu", "situ"}
    assert runner_config.activation in _SUPPORTED_FP4_ACTIVATIONS, (
        f"Only {_SUPPORTED_FP4_ACTIVATIONS} are supported for FP4 MoE, "
        f"got '{runner_config.activation}'."
    )

    if quant_info.cute_prefill is not None:
        from sglang.srt.layers.moe.moe_runner.nvfp4_cute_prefill import (
            run_routed_experts,
        )

        return StandardCombineInput(
            hidden_states=run_routed_experts(dispatch_output, quant_info)
        )
    if quant_info.cute_prefill_trtllm is not None:
        from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill_trtllm

        if nvfp4_cute_prefill_trtllm.wants(
            quant_info.cute_prefill_trtllm, dispatch_output
        ):
            return StandardCombineInput(
                hidden_states=nvfp4_cute_prefill_trtllm.run_routed_experts(
                    dispatch_output, quant_info, quant_info.cute_prefill_trtllm
                )
            )

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    # Quantize hidden states to FP4
    hidden_states_scale = dispatch_output.hidden_states_scale
    pre_quant = dispatch_output.hidden_states_pre_quant
    router_pre_quant = pre_quant
    if router_pre_quant is not None:
        from sglang.kernels.ops.moe.q38_router_front import Nvfp4RouterInput

        if not isinstance(router_pre_quant, Nvfp4RouterInput):
            router_pre_quant = None
    per_token_scale = None
    unpadded_hidden_size = hidden_states.shape[-1]
    hidden_pad = 0
    if quant_info.padded_hidden_size is not None:
        assert hidden_states_scale is None, (
            "Hidden-dim padded TRTLLM NVFP4 MoE weights need unquantized "
            "activations; FP4 dispatch is not supported."
        )
        hidden_pad = quant_info.padded_hidden_size - unpadded_hidden_size
        hidden_states = torch.nn.functional.pad(hidden_states, (0, hidden_pad))
    # Fused decode routing + quant (H502): the stock quant is skipped and its buffers
    # are filled by the fused kernel, or by the stock quant if the fused path misses.
    q38_route = (
        _Q38_FUSED_ROUTING
        and pre_quant is None
        and hidden_states_scale is None
        and hidden_pad == 0
        and not quant_info.use_per_token_activation
        and not use_routed_topk
        and not _Q38C_MK_MOE_ENABLED
        and _deferred_finalize_enabled.get()
        and TopKOutputChecker.format_is_bypassed(topk_output)
        and q38_fused_routing.wants(hidden_states.shape[0])
    )
    if router_pre_quant is not None:
        assert hidden_pad == 0 and not quant_info.use_per_token_activation
        assert hidden_states_scale is None
        hs_fp4, hs_scale_linear = router_pre_quant
    elif (
        isinstance(pre_quant, Nvfp4RoutedInputPreQuant)
        and hidden_pad == 0
        and not quant_info.use_per_token_activation
    ):
        assert pre_quant.x_fp4.shape[0] == hidden_states.shape[0]
        hs_fp4, hs_scale_linear = pre_quant.x_fp4, pre_quant.x_sf
        if pre_quant.ready is not None:
            torch.cuda.current_stream().wait_event(pre_quant.ready)
    elif hidden_states_scale is not None:
        # NVFP4 dispatch (flashinfer a2a): inputs are already FP4-quantized by
        # the dispatcher, so pass them through unchanged.
        hs_fp4 = hidden_states
        hs_scale_linear = hidden_states_scale
    elif quant_info.use_per_token_activation:
        from flashinfer import SfLayout, nvfp4_quantize

        e4m3_max = 448.0
        if (
            envs.FLASHINFER_NVFP4_4OVER6.get()
            and envs.FLASHINFER_NVFP4_4OVER6_E4M3_USE_256.get()
        ):
            e4m3_max = 256.0

        global_scale_inv = torch.full(
            (1,),
            1.0 / (e4m3_max * 6.0),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        hs_fp4_bytes, hs_sf_bytes, per_token_scale = nvfp4_quantize(
            hidden_states,
            global_scale_inv,
            sfLayout=SfLayout.layout_linear,
            per_token_activation=True,
            backend="cute-dsl",
        )

        seq_len, hidden_size = hidden_states.shape
        hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
        hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
            seq_len, hidden_size // 16
        )
    elif q38_route:
        from sglang.kernels.ops.moe.q38_fused_routing import alloc_quant_outputs

        hs_fp4, hs_scale_linear = alloc_quant_outputs(hidden_states)
    else:
        hs_fp4, hs_scale_linear = quantize_hidden_states_fp4(
            hidden_states, quant_info.w13_input_scale_quant
        )
    hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
        *hs_scale_linear.shape[:-1], -1
    )
    activation_type = get_activation_type(
        runner_config.activation, is_gated=runner_config.is_gated
    )

    # Fall back to routed path when topk was already materialized (e.g. sigmoid routing).
    if not use_routed_topk and (TopKOutputChecker.format_is_standard(topk_output)
                                or TopKOutputChecker.format_is_packed(topk_output)):  # L47: owner-routed packed ids
        use_routed_topk = True

    # Deferred outputs keep the padded width, so padded weights always finalize.
    defer_finalize = _deferred_finalize_enabled.get() and hidden_pad == 0
    if defer_finalize:
        valid_deferred_input = (
            use_routed_topk
            and (
                TopKOutputChecker.format_is_standard(topk_output)
                or TopKOutputChecker.format_is_packed(topk_output)
            )
        ) or (not use_routed_topk and TopKOutputChecker.format_is_bypassed(topk_output))
        if not valid_deferred_input:
            raise RuntimeError(
                "FP4 deferred finalize requires materialized or packed routed TopK "
                "or the logits-based bypassed TopK input"
            )

    symm_output = None
    if not defer_finalize:
        num_tokens = hs_fp4.shape[0]
        hidden_size = (
            hs_fp4.shape[-1] * 2 if hs_fp4.dtype == torch.uint8 else hs_fp4.shape[-1]
        )
        # When the dispatcher delivered pre-quantized FP4 (hidden_states is uint8),
        # the MoE output is bf16 rather than the input dtype.
        output_dtype = (
            hidden_states.dtype if hidden_states_scale is None else torch.bfloat16
        )
        # A padded kernel output is a scratch buffer; the sliced copy is the
        # tensor that reaches the all-reduce.
        symm_output = _get_fp4_moe_output_buffer(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            dtype=output_dtype,
            device=hs_fp4.device,
            symmetric=hidden_pad == 0,
        )

    if use_routed_topk:
        routing = _get_routing_for_flashinfer_routed(topk_output)
        moe_kwargs = dict(
            topk_ids=routing,
            routing_bias=None,
            hidden_states=hs_fp4,
            hidden_states_scale=hs_scale,
            gemm1_weights=quant_info.w13_weight,
            gemm1_weights_scale=quant_info.w13_weight_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=quant_info.gemm1_alpha,
            gemm1_beta=quant_info.gemm1_beta,
            gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
            gemm2_weights=quant_info.w2_weight,
            gemm2_weights_scale=quant_info.w2_weight_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=quant_info.g1_scale_c,
            output1_scale_gate_scalar=quant_info.g1_alphas,
            output2_scale_scalar=quant_info.g2_alphas,
            per_token_scale=per_token_scale,
            num_experts=quant_info.global_num_experts,
            top_k=_routing_top_k(routing),
            n_group=0,
            topk_group=0,
            intermediate_size=quant_info.intermediate_size_per_partition,
            local_expert_offset=quant_info.local_expert_offset,
            local_num_experts=quant_info.local_num_experts,
            routed_scaling_factor=None,
            routing_method_type=1,  # Unused, but must be 1 to pass validation.
            do_finalize=not defer_finalize,
            activation_type=activation_type,
            tune_max_num_tokens=_l17_tune(hs_fp4.shape[0], "site7"),
            enable_pdl=trtllm_moe_enable_pdl(hs_fp4.shape[0]),
        )
        if not defer_finalize:
            moe_kwargs["output"] = symm_output
        result = trtllm_fp4_block_scale_routed_moe(**moe_kwargs)
        if defer_finalize:
            result = _make_deferred_finalize_output(
                result,
                top_k=_routing_top_k(routing),
            )
        else:
            result = result[0]
    else:
        assert TopKOutputChecker.format_is_bypassed(topk_output)

        router_logits = topk_output.router_logits
        topk_config = topk_output.topk_config
        routing_method_type = quant_info.routing_method_type

        correction_bias = topk_config.correction_bias
        moe_kwargs = dict(
            routing_logits=router_logits,
            routing_bias=correction_bias,
            hidden_states=hs_fp4,
            hidden_states_scale=hs_scale,
            gemm1_weights=quant_info.w13_weight,
            gemm1_weights_scale=quant_info.w13_weight_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=quant_info.gemm1_alpha,
            gemm1_beta=quant_info.gemm1_beta,
            gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
            gemm2_weights=quant_info.w2_weight,
            gemm2_weights_scale=quant_info.w2_weight_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=quant_info.g1_scale_c,
            output1_scale_gate_scalar=quant_info.g1_alphas,
            output2_scale_scalar=quant_info.g2_alphas,
            per_token_scale=per_token_scale,
            num_experts=quant_info.global_num_experts,
            top_k=topk_config.top_k,
            n_group=topk_config.num_expert_group,
            topk_group=topk_config.topk_group,
            intermediate_size=quant_info.intermediate_size_per_partition,
            local_expert_offset=quant_info.local_expert_offset,
            local_num_experts=quant_info.local_num_experts,
            routed_scaling_factor=runner_config.routed_scaling_factor,
            routing_method_type=(
                routing_method_type
                if routing_method_type is not None
                else RoutingMethodType.Default
            ),
            do_finalize=not defer_finalize,
            activation_type=activation_type,
            tune_max_num_tokens=_l17_tune(hs_fp4.shape[0], "site8"),
            enable_pdl=trtllm_moe_enable_pdl(hs_fp4.shape[0]),
        )
        if not defer_finalize:
            moe_kwargs["output"] = symm_output
        elif hidden_pad == 0 and get_parallel().tp_size == 1:
            # Preserve the eagerly tuned full-width output shape in the cache key;
            # do_finalize=False leaves this buffer unwritten.
            moe_kwargs["output"] = hs_fp4.new_empty(
                (hs_fp4.shape[0], hs_fp4.shape[1] * 2), dtype=torch.bfloat16
            )

        result = None
        if q38_route:
            result = q38_fused_routing.run(
                hidden_states=hidden_states,
                topk_output=topk_output,
                quant_info=quant_info,
                moe_kwargs=moe_kwargs,
            )
            if result is None:
                hs_fp4, hs_scale_linear = quantize_hidden_states_fp4(
                    hidden_states, quant_info.w13_input_scale_quant
                )
                moe_kwargs["hidden_states"] = hs_fp4
                moe_kwargs["hidden_states_scale"] = hs_scale_linear.view(
                    torch.float8_e4m3fn
                ).reshape(*hs_scale_linear.shape[:-1], -1)
        if _Q38C_MK_MOE_ENABLED:
            from sglang.kernels.ops.moe.q38_mk_q35 import maybe_run_service

            result = maybe_run_service(moe_kwargs)
        if result is None:
            result = trtllm_fp4_block_scale_moe(**moe_kwargs)
        if defer_finalize:
            result = _make_deferred_finalize_output(result, top_k=topk_config.top_k)
        else:
            result = result[0]

    if hidden_pad > 0:
        unpadded_result = _get_fp4_moe_output_buffer(
            num_tokens=result.shape[0],
            hidden_size=unpadded_hidden_size,
            dtype=result.dtype,
            device=result.device,
            symmetric=True,
        )
        unpadded_result.copy_(result[:, :unpadded_hidden_size])
        result = unpadded_result

    return StandardCombineInput(hidden_states=result)


@dataclass
class FlashInferTrtllmBf16MoeQuantInfo(MoeQuantInfo):
    """Quantization payload consumed by FlashInfer TRT-LLM BF16 MoE kernels."""

    gemm1_weights: torch.Tensor
    gemm2_weights: torch.Tensor

    # Expert-parallel metadata
    global_num_experts: int
    local_expert_offset: int


def fused_experts_none_to_flashinfer_trtllm_bf16(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferTrtllmBf16MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    use_routed_topk: bool = False,
) -> StandardCombineInput:
    # lazy import
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import RoutingMethodType

    materialized_topk = not use_routed_topk and TopKOutputChecker.format_is_standard(
        dispatch_output.topk_output
    )
    use_routed_topk |= materialized_topk
    trtllm_bf16_routed_moe = None
    trtllm_bf16_moe = None
    if use_routed_topk:
        try:
            from flashinfer.fused_moe import trtllm_bf16_routed_moe
        except ImportError as e:
            raise ImportError(
                "Can't import trtllm_bf16_routed_moe from flashinfer. "
                "Please check flashinfer version to use bf16 with flashinfer_trtllm_routed backend."
            ) from e
    else:
        try:
            from flashinfer.fused_moe import trtllm_bf16_moe
        except ImportError as e:
            raise ImportError(
                "Can't import trtllm_bf16_moe from flashinfer. "
                "Please check flashinfer version to use bf16 with flashinfer_trtllm backend."
            ) from e

    _SUPPORTED_BF16_ACTIVATIONS = {"silu", "relu2"}
    assert runner_config.activation in _SUPPORTED_BF16_ACTIVATIONS, (
        f"Only {_SUPPORTED_BF16_ACTIVATIONS} are supported for flashinfer trtllm bf16 moe, "
        f"got '{runner_config.activation}'."
    )
    if not use_routed_topk:
        assert dispatch_output.topk_output.topk_config.renormalize, (
            "Renormalize is required for flashinfer trtllm moe"
        )
    assert runner_config.num_fused_shared_experts == 0, (
        "Fused shared experts are not supported for flashinfer trtllm moe"
    )
    activation_type = get_activation_type(
        runner_config.activation, is_gated=runner_config.is_gated
    )

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    defer_finalize = _deferred_finalize_enabled.get()
    if (
        defer_finalize
        and use_routed_topk
        and not TopKOutputChecker.format_is_standard(topk_output)
    ):
        raise RuntimeError(
            "BF16 deferred finalize with routed TopK requires materialized input"
        )

    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        if use_routed_topk:
            assert runner_config.top_k is not None, (
                "runner_config.top_k is required for flashinfer_trtllm_routed."
            )
            routing_method_type = (
                RoutingMethodType.TopK
                if materialized_topk
                else runner_config.routing_method_type
            )
            if routing_method_type is None:
                routing_method_type = RoutingMethodType.Default
            elif routing_method_type == RoutingMethodType.DeepSeekV3:
                routing_method_type = RoutingMethodType.TopK

            routing = _get_routing_for_flashinfer_routed(topk_output)
            final_hidden_states = trtllm_bf16_routed_moe(
                topk_ids=routing,
                hidden_states=hidden_states,
                gemm1_weights=quant_info.gemm1_weights,
                gemm2_weights=quant_info.gemm2_weights,
                num_experts=quant_info.global_num_experts,
                top_k=runner_config.top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=runner_config.intermediate_size_per_partition,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=runner_config.num_local_experts,
                routing_method_type=routing_method_type,
                routed_scaling_factor=(
                    runner_config.routed_scaling_factor
                    if runner_config.routed_scaling_factor is not None
                    else 1.0
                ),
                do_finalize=not defer_finalize,
                enable_pdl=trtllm_moe_enable_pdl(hidden_states.shape[0]),
                tune_max_num_tokens=_l17_tune(hidden_states.shape[0], "site9"),
                activation_type=activation_type,
            )
            if defer_finalize:
                final_hidden_states = _make_deferred_finalize_output(
                    final_hidden_states,
                    top_k=runner_config.top_k,
                )
        else:
            assert TopKOutputChecker.format_is_bypassed(topk_output)
            topk_config = topk_output.topk_config

            # Call the fused kernel
            final_hidden_states = trtllm_bf16_moe(
                routing_logits=topk_output.router_logits,
                routing_bias=topk_config.correction_bias,
                hidden_states=hidden_states,
                gemm1_weights=quant_info.gemm1_weights,
                gemm2_weights=quant_info.gemm2_weights,
                num_experts=quant_info.global_num_experts,
                top_k=topk_config.top_k,
                n_group=topk_config.num_expert_group,
                topk_group=topk_config.topk_group,
                intermediate_size=runner_config.intermediate_size_per_partition,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=runner_config.num_local_experts,
                routing_method_type=runner_config.routing_method_type,
                routed_scaling_factor=runner_config.routed_scaling_factor,
                tune_max_num_tokens=_l17_tune(hidden_states.shape[0], "site10"),
                activation_type=activation_type,
                do_finalize=not defer_finalize,
            )
            if defer_finalize:
                final_hidden_states = _make_deferred_finalize_output(
                    final_hidden_states, top_k=topk_config.top_k
                )

    return StandardCombineInput(hidden_states=final_hidden_states)


@register_fused_func("none", "flashinfer_trtllm")
def fused_experts_none_to_flashinfer_trtllm(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """Dispatch to FP8 or FP4 FlashInfer TRT-LLM MoE based on quant_info type."""
    if isinstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_fp4(
            dispatch_output, quant_info, runner_config
        )
    if isinstance(quant_info, FlashInferTrtllmFp8MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_fp8(
            dispatch_output, quant_info, runner_config
        )
    if isinstance(quant_info, FlashInferTrtllmBf16MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_bf16(
            dispatch_output, quant_info, runner_config
        )
    raise TypeError(
        f"Unexpected quant_info type for flashinfer_trtllm: {type(quant_info)}"
    )


@register_fused_func("none", "flashinfer_trtllm_routed")
def fused_experts_none_to_flashinfer_trtllm_routed(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    if isinstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_fp4(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    if isinstance(quant_info, FlashInferTrtllmFp8MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_fp8(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    if isinstance(quant_info, FlashInferTrtllmBf16MoeQuantInfo):
        return fused_experts_none_to_flashinfer_trtllm_bf16(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    raise TypeError(
        f"Unexpected quant_info type for flashinfer_trtllm_routed: {type(quant_info)}"
    )


@register_fused_func("flashinfer", "flashinfer_trtllm")
@register_fused_func("flashinfer", "flashinfer_trtllm_routed")
def fused_experts_flashinfer_to_flashinfer_trtllm(
    dispatch_output: FlashinferDispatchOutput | StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> FlashinferCombineInput | StandardCombineInput:
    """Fused function for FlashInfer A2A + TRT-LLM Gen MoE.

    Both one-sided decode and AG+RS prefill materialize routing IDs and weights,
    so the regular and explicitly-routed backend names enter TRT-LLM's routed
    kernel. The dispatch formats share the fields consumed by the implementation;
    only the combine wrapper differs.
    """
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardDispatchOutput,
    )

    if isinstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo):
        result = fused_experts_none_to_flashinfer_trtllm_fp4(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    elif isinstance(quant_info, FlashInferTrtllmFp8MoeQuantInfo):
        mxfp8_dispatch = (
            quant_info.use_mxfp8
            and dispatch_output.hidden_states.dtype == torch.float8_e4m3fn
        )
        if mxfp8_dispatch:
            if dispatch_output.hidden_states_scale is None:
                raise ValueError(
                    "FlashInfer A2A + TRT-LLM Gen MXFP8 MoE requires activation "
                    "scales alongside the FP8 dispatch payload."
                )
        else:
            if dispatch_output.hidden_states.dtype != torch.bfloat16:
                raise TypeError(
                    "FlashInfer A2A + TRT-LLM Gen FP8 MoE requires a BF16 "
                    f"dispatch payload, got {dispatch_output.hidden_states.dtype}."
                )
            if dispatch_output.hidden_states_scale is not None:
                raise ValueError(
                    "FlashInfer A2A + TRT-LLM Gen FP8 MoE quantizes locally; "
                    "the BF16 dispatch payload must not carry activation scales."
                )
        result = fused_experts_none_to_flashinfer_trtllm_fp8(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    elif isinstance(quant_info, FlashInferTrtllmBf16MoeQuantInfo):
        result = fused_experts_none_to_flashinfer_trtllm_bf16(
            dispatch_output,
            quant_info,
            runner_config,
            use_routed_topk=True,
        )
    else:
        raise TypeError(
            f"Unexpected quant_info type for flashinfer a2a + flashinfer_trtllm: {type(quant_info)}"
        )
    if (
        isinstance(quant_info, FlashInferTrtllmFp8MoeQuantInfo)
        and result.hidden_states.dtype != torch.bfloat16
    ):
        raise TypeError(
            "FlashInfer A2A + TRT-LLM Gen FP8 MoE must return a BF16 combine "
            f"payload, got {result.hidden_states.dtype}."
        )
    if isinstance(dispatch_output, StandardDispatchOutput):
        return result
    return FlashinferCombineInput(hidden_states=result.hidden_states)


# Register the experimental experimental_sgl_trtllm MoE fused-func (MoeRunner needs it at
# build time even for LoRA); gated by the master switch so the upstream path is untouched.
if _SGLANG_EXPERIMENTAL_LORA_OPTI:
    from sglang.srt.lora.trtllm_lora_temp import sgl_backend  # noqa: E402,F401


# L44 route front (default off): a2a-none DEP decode. Every rank runs the MoE on the gathered rows with its own expert window.
# For the listed row counts the stock routing (FlashInfer routingIndices*) is replaced by TRT's MoeRouteFront (routing only:
# ids, BF16 weights, window tables) + FlashInfer's prepared-routing body at a pinned tactic ("rows:tile:config,..").
#   SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_ROWS / SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_TACTICS: FromLogits call (trtllm_fp4_block_scale_moe), front reads the BF16 logits.
#   SGLANG_Q38_MOE_ROUTE_FRONT_ROWS / SGLANG_Q38_MOE_ROUTE_FRONT_TACTICS: routed call with FO (L47 OWNK) packed int32 ids (trtllm_fp4_block_scale_routed_moe),
#   front reads the packed words (packed32). Both: deferred finalize returns the stock triple; do_finalize=True finalizes into
#   a fixed buffer and copies into the caller's output. SGLANG_L44_D2_CHECK=1 shadow-checks the FromLogits path.
#   SGLANG_Q38_MOE_ROUTE_FRONT_EP_TILES=1: offer EP-sized MoE tiles to the tuner and to the front's tactic guard (ibc MT 6edadaf75f).
def _l44_tac(name):
    return {int(a): (int(b), int(c)) for a, b, c in (kv.split(":") for kv in os.environ.get(name, "").split(",") if kv)}


_L44_TAC = _l44_tac("SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_TACTICS")
_L44_R_TAC = _l44_tac("SGLANG_Q38_MOE_ROUTE_FRONT_TACTICS")
_L44_STATE: dict = {}
_L44_LOGGED: set = set()
_L44_D2_ROWS = {int(r) for r in os.environ.get("SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_ROWS", "").split(",") if r}
_L44_R_ROWS = {int(r) for r in os.environ.get("SGLANG_Q38_MOE_ROUTE_FRONT_ROWS", "").split(",") if r}
_L44_D2_CHECK = os.environ.get("SGLANG_L44_D2_CHECK", "") == "1"
_D3_DEP = os.environ.get("SGLANG_Q38_D3_DEP", "0") == "1"  # q38_d3_dep: D3 FC1 + FC2 behind the front
_L44_PIN: list = []


def _l44_route_logits_front(rows, tile, num_local, packed=False, fx=0):
    key = ("rlog", rows, tile, num_local, packed) + ((("fx", fx),) if fx else ())
    if key in _L44_STATE:
        return _L44_STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from sglang.kernels.ops.trtllm_cute.moe_route_front import ROUTE_CLUSTER, ROUTE_CLUSTER_WIDE, ROUTE_THREADS, MoeRouteFrontKernel

    fast2 = 1 if rows >= 513 else 0
    fn = None
    for lean in ((True, False) if rows <= 256 else (False,)):
        cfg = dict(num_rows=rows, k_extent=2560, num_experts=512, top_k=10, num_local=num_local, tile=tile, a_stride=2560,
                   cluster=ROUTE_CLUSTER if lean else ROUTE_CLUSTER_WIDE, quant_clusters=7 if lean else 3,
                   threads=ROUTE_THREADS, lean=lean)
        if MoeRouteFrontKernel.supports(ids_in=packed, fast2=fast2, **cfg):
            extra = dict(packed32=True) if packed else {}
            if fx:  # MOED5 FX: polls the FX pack's armed packed ids (no entry wait); non-lean only (ids_in)
                if lean:
                    continue
                extra["fx"] = fx
            kern = MoeRouteFrontKernel(use_pdl=True, fast2=fast2, route_only=True, ids_in=packed, early=not lean,
                                       lean_wait=False, **extra, **cfg)
            z = cutlass.Int64(0)
            fn = cute.compile(kern, z, z, z, z, z, z, z, z, cutlass.Int32(0), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
            break
    if fn is None:
        logger.info("L44 front: shape not supported rows=%d tile=%d local=%d packed=%s fx=%d", rows, tile, num_local,
                    packed, fx)
    _L44_STATE[key] = fn
    return fn


def _l44_check_print():
    cnt = _L44_STATE.get("chk")
    if cnt is None or torch.cuda.is_current_stream_capturing():
        return
    import time

    now = time.time()
    if now - _L44_STATE.get("chk_t", 0.0) < 30.0:
        return
    _L44_STATE["chk_t"] = now
    c = cnt.tolist()
    logger.info("L44 D2 CHECK calls=%d rows=%d ids_rows_differ=%d weight_rows_differ=%d out_rows_differ=%d "
                "active_differ=%d out_maxabs=%.4g", c[0], c[1], c[2], c[3], c[4], c[5], _L44_STATE["chk_max"].item())


def _l44_check_thread(dev):
    # graph replays never re-enter Python, so a side thread reads the device counters every 60 s (check arm only)
    import threading
    import time

    def loop():
        torch.cuda.set_device(dev)
        st = torch.cuda.Stream(dev)
        while True:
            time.sleep(60)
            with torch.cuda.stream(st):
                c = _L44_STATE["chk"].tolist()
                m = _L44_STATE["chk_max"].item()
                wm = _L44_STATE["chk_wmax"].item()
                l2 = _L44_STATE["chk_l2"].tolist()
                nf = _L44_STATE["chk_nf"].tolist()
                fb = _L44_STATE["chk_first"].tolist()
            logger.info("L44 D2 CHECK calls=%d rows=%d ids_rows_differ=%d weight_rows_differ=%d out_rows_differ=%d "
                        "active_differ=%d out_maxabs=%.4g weight_maxabs=%.4g out_rel_l2=%.3g nonfinite_rows mine_only=%d "
                        "ref_only=%d both=%d ref_nf_valid_slot=%d ref_nf_masked_slot=%d first_bad call=%d rows=%d "
                        "capturing=%d (thread)", c[0], c[1], c[2], c[3], c[4], c[5], m, wm,
                        (l2[0] / l2[1]) ** 0.5 if l2[1] > 0 else 0.0, nf[0], nf[1], nf[2], nf[3], nf[4], fb[1], fb[2], fb[3])

    threading.Thread(target=loop, daemon=True, name="l44-check").start()


def _l44_fin(g, w, e, rows, ref=False):
    """Finalize as the served path does: a masked slot (e = -1) adds 0 (multiplying its gathered row by 0 turns NaN into NaN).
    ref=True also returns rows whose valid slots gather a non-finite row, and rows only the old 0-multiply form made non-finite."""
    e = e.reshape(rows, 10).long()
    v = (e >= 0).unsqueeze(-1)
    x = g[e.clamp(min=0)].float()
    w = w.float().reshape(rows, 10).unsqueeze(-1)
    out = torch.where(v, x * w, 0.0).sum(1)
    if not ref:
        return out
    valid = (~x.isfinite().all(dim=-1) & v.squeeze(-1)).any(dim=1)
    masked = ~(x * (w * v)).sum(1).isfinite().all(dim=1) & out.isfinite().all(dim=1)
    return out, valid, masked


def _l44_chk_out(a, b, rv, rm, rows):
    """Finalized rows: non-finite rows by side (mine only / ref only / both), ref valid-slot / masked-slot non-finite rows and
    the first call with either (call, rows, capturing; device-side so graph replays keep it); max abs and rel L2 over rows
    finite on both."""
    fa, fb = a.isfinite().all(dim=1), b.isfinite().all(dim=1)
    _L44_STATE["chk_nf"] += torch.stack([(~fa & fb).sum(), (fa & ~fb).sum(), (~fa & ~fb).sum(), rv.sum(), rm.sum()])
    f = _L44_STATE["chk_first"]
    cur = torch.stack([torch.ones_like(f[0]), _L44_STATE["chk"][0], torch.full_like(f[0], rows),
                       torch.full_like(f[0], int(torch.cuda.is_current_stream_capturing()))])
    f.copy_(torch.where((f[0] == 0) & (rv | rm).any(), cur, f))
    d = torch.where((fa & fb).unsqueeze(1), a - b, 0.0)
    torch.maximum(_L44_STATE["chk_max"], d.abs().max(), out=_L44_STATE["chk_max"])
    _L44_STATE["chk_l2"] += torch.stack([d.double().square().sum(), torch.where(fb.unsqueeze(1), b, 0.0).double().square().sum()])


def _l44_check(kw, orig, logits, tids, tw, e2p, gemm2, tile, config, nl, off):
    rows = logits.shape[0]
    if "chk" not in _L44_STATE:
        _L44_STATE["chk"] = torch.zeros(6, dtype=torch.int64, device=logits.device)
        _L44_STATE["chk_max"] = torch.zeros((), dtype=torch.float32, device=logits.device)
        _L44_STATE["chk_wmax"] = torch.zeros((), dtype=torch.float32, device=logits.device)
        _L44_STATE["chk_l2"] = torch.zeros(2, dtype=torch.float64, device=logits.device)
        _L44_STATE["chk_nf"] = torch.zeros(5, dtype=torch.int64, device=logits.device)
        _L44_STATE["chk_first"] = torch.zeros(4, dtype=torch.int64, device=logits.device)
        _l44_check_thread(logits.device)
    cnt = _L44_STATE["chk"]
    _L44_PIN.append([tile, config])
    try:
        ref = orig(**kw)
    finally:
        _L44_PIN.pop()
    p = torch.softmax(logits.float(), dim=1)
    rid = torch.topk(p, 10, dim=1).indices.sort(dim=1).values
    fid = tids.long().sort(dim=1).values
    ids_bad = (rid != fid).any(dim=1)
    wd = (tw.float().sort(dim=1).values - ref[1].float().sort(dim=1).values).abs()
    w_bad = wd.gt(0).any(dim=1)
    torch.maximum(_L44_STATE["chk_wmax"], wd.max(), out=_L44_STATE["chk_wmax"])

    a = _l44_fin(gemm2, tw, e2p, rows)
    b, rv, rm = _l44_fin(ref[0] if isinstance(ref[0], torch.Tensor) else torch.from_dlpack(ref[0]), ref[1], ref[2], rows, ref=True)
    out_bad = (a != b).any(dim=1)
    act_f = torch.zeros(512, dtype=torch.int32, device=logits.device).index_add_(
        0, fid.reshape(-1), torch.ones(rows * 10, dtype=torch.int32, device=logits.device))[off:off + nl].gt(0).sum()
    act_r = torch.zeros(512, dtype=torch.int32, device=logits.device).index_add_(
        0, rid.reshape(-1), torch.ones(rows * 10, dtype=torch.int32, device=logits.device))[off:off + nl].gt(0).sum()
    cnt += torch.stack([torch.ones((), dtype=torch.int64, device=logits.device), torch.full((), rows, dtype=torch.int64, device=logits.device),
                        ids_bad.sum(), w_bad.sum(), out_bad.sum(), (act_f != act_r).long()])
    _l44_chk_out(a, b, rv, rm, rows)


def _l44_check_packed(kw, orig, tw, e2p, gemm2, tile, config):
    """SGLANG_L44_D2_CHECK on the routed (packed ids) front: the stock routed call at the same tactic on the same
    inputs; counts rows whose sorted weights or finalized outputs differ (ids are inside the packed words)."""
    rows = tw.shape[0]
    if "chk" not in _L44_STATE:
        _L44_STATE["chk"] = torch.zeros(6, dtype=torch.int64, device=tw.device)
        _L44_STATE["chk_max"] = torch.zeros((), dtype=torch.float32, device=tw.device)
        _L44_STATE["chk_wmax"] = torch.zeros((), dtype=torch.float32, device=tw.device)
        _L44_STATE["chk_l2"] = torch.zeros(2, dtype=torch.float64, device=tw.device)
        _L44_STATE["chk_nf"] = torch.zeros(5, dtype=torch.int64, device=tw.device)
        _L44_STATE["chk_first"] = torch.zeros(4, dtype=torch.int64, device=tw.device)
        _l44_check_thread(tw.device)
    _L44_PIN.append([tile, config])
    try:
        ref = orig(**kw)
    finally:
        _L44_PIN.pop()
    as_t = lambda x: x if isinstance(x, torch.Tensor) else torch.from_dlpack(x)  # noqa: E731
    rw = tw if ref[1] is None else as_t(ref[1])
    wd = (tw.float().sort(dim=1).values - rw.float().view(rows, -1).sort(dim=1).values).abs()

    a = _l44_fin(as_t(gemm2), tw, as_t(e2p), rows)
    b, rv, rm = _l44_fin(as_t(ref[0]), rw, as_t(ref[2]), rows, ref=True)
    one = torch.ones((), dtype=torch.int64, device=tw.device)
    _L44_STATE["chk"] += torch.stack([one, one * rows, one * 0, wd.gt(0).any(dim=1).sum(), (a != b).any(dim=1).sum(), one * 0])
    _l44_chk_out(a, b, rv, rm, rows)
    torch.maximum(_L44_STATE["chk_wmax"], wd.max(), out=_L44_STATE["chk_wmax"])


def _l44_front_moe(form, rows_set, tac, kw, src, orig):
    """Front + DA body for one call, or None (caller runs stock). form: "route front" (logits) / "routed front" (packed ids)."""
    packed = form == "routed front"
    rows = src.shape[0]
    nl, off = kw.get("local_num_experts"), kw.get("local_expert_offset", 0)
    fin = kw.get("do_finalize", True)
    fx = 0
    if packed:
        from sglang.srt.layers.q38_dp import pack_gather as _pgx

        fx = _pgx.FX_SPIN_NS if src.data_ptr() in _pgx.FX_PTRS else 0
    why = None
    if rows not in rows_set or rows not in tac:
        why = "rows"
    elif fx and _L44_D2_CHECK:
        why = "fx with the D2 check (it re-reads the routed ids)"
    elif not ((src.dtype == torch.int32 and tuple(src.shape) == (rows, 10)) if packed else
              (src.dtype == torch.bfloat16 and tuple(src.shape) == (rows, 512))):
        why = "input %s %s" % (src.dtype, tuple(src.shape))
    elif not (src.is_contiguous() and kw.get("num_experts") == 512 and kw.get("top_k") == 10 and nl in (64, 128)
              and off % nl == 0 and kw.get("routing_bias") is None and not kw.get("n_group") and not kw.get("topk_group")
              and kw.get("per_token_scale") is None and kw["hidden_states"].dtype == torch.uint8
              and (not fin or kw.get("output") is not None)):
        why = "config"
    d3 = False
    if packed and _D3_DEP and not fin:
        from sglang.srt.layers.q38_dp import pack_gather as _pg

        rk = _pg.RANKED.pop(src.data_ptr(), None)
        if rk is not None:  # P': the pack ranked the picks; D3 builds its tables (no route front)
            from sglang.srt.layers.moe.moe_runner import q38_d3_dep

            if why is None and q38_d3_dep.ready_routed(kw, rows, nl):
                gemm2, e2p = q38_d3_dep.run_routed(kw, rk[0], rk[2], rows, nl)
                _l44_d2_count(rows, nl, off, 32, -1, form + " d3 route")
                return [gemm2, rk[1], e2p]
            _l44_ranked_drop(rk, rows, f"route not ready ({why})")
    if why is None and _D3_DEP and not fin:
        from sglang.srt.layers.moe.moe_runner import q38_d3_dep

        rem = rows * 10
        d3 = q38_d3_dep.ready(kw, rows, nl, min(nl, rem) + (rem - min(nl, rem)) // 32)
    if why is None and torch.cuda.is_current_stream_capturing() and (
            ("rlog", rows, 32 if d3 else tac[rows][0], nl, packed) + ((("fx", fx),) if fx else ())) not in _L44_STATE:
        why = "first use in capture"
    if why is not None:
        if why != "rows":
            _l44_not_taken(rows, why, form)
        return None
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

    from sglang.srt.layers.moe.moe_runner.q38_fused_routing import _stock_runner

    tile, config = (32, -1) if d3 else tac[rows]  # D3 reads tile-32 tables (one tile = one virtual expert)
    fn = _l44_route_logits_front(rows, tile, nl, packed, fx)
    if fn is None:
        return None
    dev = src.device
    tkey = ("d2tab", form, rows, tile, nl)  # shared by every MoE layer (one stream, consumed before the next layer), as K39
    if tkey not in _L44_STATE:
        if torch.cuda.is_current_stream_capturing():
            _l44_not_taken(rows, "tables not built before capture", form)
            return None
        rem = rows * 10
        ctas = min(nl, rem) + (rem - min(nl, rem)) // tile
        sizes = [rows * 10, (ctas + 1) * tile, ctas, ctas, 1, 1]
        tab = torch.zeros(sum(sizes) + 64, dtype=torch.int32, device=dev)
        tw = torch.zeros((rows, 10), dtype=torch.bfloat16, device=dev)
        tids = torch.zeros((rows, 10), dtype=torch.int32, device=dev)
        e2p, p2t, cte, ctl, nct, npd = torch.split(tab[: sum(sizes)], sizes)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        md = TrtllmMoERoutingMetadataSlot(
            tile_n=tile, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=e2p, permuted_idx_to_token_idx=p2t,
            expert_weights=tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
            cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
        out = torch.empty((rows, 2560), dtype=torch.bfloat16, device=dev)
        logits = src if not packed else torch.zeros((rows, 512), dtype=torch.bfloat16, device=dev)
        _L44_STATE[tkey] = (tab, tids, tw, md, e2p, out, logits)
    tab, tids, tw, md, e2p, out, dummy = _L44_STATE[tkey]
    if d3:
        import cuda.bindings.driver as cuda
        import cutlass

        z = cutlass.Int64(0)
        fn(cutlass.Int64(src.data_ptr()), z, z, z, z, cutlass.Int64(tids.data_ptr()), cutlass.Int64(tw.data_ptr()),
           cutlass.Int64(tab.data_ptr()), cutlass.Int32(off), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        gemm2 = q38_d3_dep.run(kw, md, rows, nl)
        _l44_d2_count(rows, nl, off, tile, config, form + " d3")
        if _L44_D2_CHECK and packed:
            _l44_check_packed(kw, orig, tw, e2p, gemm2, *tac[rows])
        elif _L44_D2_CHECK:
            _l44_check(kw, orig, src, tids, tw, e2p, gemm2, *tac[rows], nl, off)
        return [gemm2, tw, e2p]
    mk = {k: v for k, v in kw.items() if k != "topk_ids"}
    mk.update(output=out, do_finalize=fin)
    if packed:
        mk["routing_method_type"] = 4  # the DA body reads the front's tables; the routed call's placeholder type 1 is unused
    inputs = MoeRunnerInputs(output=out, routing_logits=src if not packed else dummy, topk_ids=tids, expert_weights=tw,
                             hidden_states=kw["hidden_states"], hidden_states_scale=kw["hidden_states_scale"],
                             gemm1_lora_delta=None, per_token_scale=None)
    runner, _, rkw = _stock_runner(mk, inputs)
    rkw["do_finalize"] = fin
    flat = inputs.to_list()
    mdl = list(md.tensors())
    wkey = ("d2ws", form, fin, rows, tile, config, nl)
    if wkey not in _L44_STATE:
        if torch.cuda.is_current_stream_capturing():
            _l44_not_taken(rows, "workspace not built before capture", form)
            return None
        try:  # a tactic picked for a neighbouring row count may not exist at this one: fall back to stock for good
            ok = [tile, config] in [[int(v) for v in t] for t in runner.get_valid_tactics(flat, None)]
        except Exception:
            ok = True
        try:
            if ok:
                _L44_STATE[wkey] = runner.forward(flat, tactic=[tile, config], do_preparation=True, da_routing_metadata=mdl, **rkw)
        except Exception as e:
            logger.info("L44 %s workspace prepare failed rows=%d tactic=%d:%d: %r", form, rows, tile, config, e)
            ok = False
        if not ok:
            rows_set.discard(rows)
            _l44_not_taken(rows, "tactic %d:%d not valid at this row count" % (tile, config), form)
            return None
    import cuda.bindings.driver as cuda
    import cutlass

    z = cutlass.Int64(0)
    fn(cutlass.Int64(src.data_ptr()), z, z, z, z, cutlass.Int64(tids.data_ptr()), cutlass.Int64(tw.data_ptr()),
       cutlass.Int64(tab.data_ptr()), cutlass.Int32(off), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    res = runner.forward(flat, tactic=[tile, config], da_routing_metadata=mdl, da_body_workspace=_L44_STATE[wkey], **rkw)
    _l44_d2_count(rows, nl, off, tile, config, form + (" fin" if fin else ""))
    if fin:
        kw["output"].copy_(out)
        return [kw["output"]]
    gemm2 = res[0] if isinstance(res[0], torch.Tensor) else torch.from_dlpack(res[0])
    if _MOE_LOWM_FC2 and (tile, config) in _L44_LOWM_TK and _L44_STATE.get("lowm_ctx"):
        gemm2 = _l44_lowm(kw, md, _L44_STATE[wkey], gemm2, _L44_LOWM_TK[(tile, config)], wkey, form)
    if _L44_D2_CHECK and not packed:
        _l44_check(kw, orig, src, tids, tw, e2p, gemm2, tile, config, nl, off)
    elif _L44_D2_CHECK:
        _l44_check_packed(kw, orig, tw, e2p, gemm2, tile, config)
    return [gemm2, tw, e2p]


# L44 low-M FC2 (default off, SGLANG_Q38_MOE_LOWM_FC2=1): for the front's deferred-finalize calls at a tile-8 tactic listed in
# _L44_LOWM_TK, TRT's moe_lowm_fc2 (CuTe DSL, bit for bit the FC2 cubin of that tile K) re-runs FC2 into its own buffer,
# which is returned as gemm2. Only inside FullCudaGraphBackend.capture_one (warmups + capture); after capture the FC2
# cubin nodes that feed only lowm nodes are removed from the graph, so the graph runs FC1 -> lowm.
_MOE_LOWM_FC2 = os.environ.get("SGLANG_Q38_MOE_LOWM_FC2") == "1"
_L44_LOWM_TK = {(8, 80): 256}  # FC2 cubin of (8, 80) is ..._t128x8x256_... (L44/dep8/fc2b-X-175322/run.log)
_L44_LOWM_FULL_EDGE = os.environ.get("SGLANG_Q38_MOE_LOWM_FC2_FULL_EDGE") == "1"


def _l44_lowm(kw, md, ws, gemm2, tile_k, wkey, form):
    cap = torch.cuda.is_current_stream_capturing()
    okey = ("lowm_out",) + wkey
    if cap and (okey not in _L44_STATE or "lowm_ready" not in _L44_STATE):  # compile + buffer need an eager call first
        _l44_not_taken(gemm2.shape[0], "lowm: no eager call before capture", form)
        return gemm2
    try:
        from sglang.kernels.ops.trtllm_cute.moe_lowm_fc2 import moe_lowm_fc2

        if okey not in _L44_STATE:  # +64 rows: the microbench's clean run needed slack past the padded rows
            _L44_STATE[okey] = torch.empty((gemm2.shape[0] + 64, gemm2.shape[1]), dtype=torch.bfloat16, device=gemm2.device)
        out = _L44_STATE[okey]
        nl, half_i = kw["local_num_experts"], kw["intermediate_size"] // 2
        w2 = kw["gemm2_weights"].view(torch.uint8).reshape(nl, gemm2.shape[1], half_i)
        w2_sf = kw["gemm2_weights_scale"].view(torch.uint8).reshape(nl, gemm2.shape[1], half_i // 8)
        as_t = lambda x: x if isinstance(x, torch.Tensor) else torch.from_dlpack(x)  # noqa: E731
        moe_lowm_fc2(as_t(ws[0]).view(torch.uint8), as_t(ws[1]).view(torch.uint8), w2, w2_sf, kw["output2_scale_scalar"],
                     md.cta_idx_xy_to_batch_idx, md.cta_idx_xy_to_mn_limit, md.num_non_exiting_ctas.view(-1), out,
                     cubin_k_tile=tile_k)
    except Exception as e:
        if cap:
            raise
        logger.info("L44 lowm failed rows=%d, staying on the FC2 cubin: %r", gemm2.shape[0], e)
        _L44_LOWM_TK.clear()
        return gemm2
    _L44_STATE["lowm_ready"] = True
    if cap:
        _L44_STATE["lowm_cap"] = _L44_STATE.get("lowm_cap", 0) + 1
    if ("lowm", form, gemm2.shape[0], cap) not in _L44_LOGGED:
        _L44_LOGGED.add(("lowm", form, gemm2.shape[0], cap))
        logger.info("L44 lowm engaged: %s rows=%d padded=%d tileK=%d capturing=%s", form, md.expert_weights.shape[0],
                    gemm2.shape[0], tile_k, cap)
    return out[: gemm2.shape[0]]


def _l44_drv_ok(r):
    import cuda.bindings.driver as drv

    e = r[0] if isinstance(r, tuple) else r
    if e != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {e}")
    return r


def _l44_node_name(n):
    import cuda.bindings.driver as drv

    if _l44_drv_ok(drv.cuGraphNodeGetType(n))[1] != drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
        return ""
    p = _l44_drv_ok(drv.cuGraphKernelNodeGetParams(n))[1]
    for attr, getter in (("func", "cuFuncGetName"), ("kern", "cuKernelGetName")):
        h = getattr(p, attr, None)
        if h is None or int(h) == 0 or not hasattr(drv, getter):
            continue
        r = getattr(drv, getter)(h)
        if r[0] == drv.CUresult.CUDA_SUCCESS:
            return r[1].decode() if isinstance(r[1], bytes) else str(r[1])
    return "?"


def _l44_edges(graph):
    import cuda.bindings.driver as drv

    for name in ("cuGraphGetEdges", "cuGraphGetEdges_v2"):
        f = getattr(drv, name, None)
        if f is None:
            continue
        n = _l44_drv_ok(f(graph, 0))[-1]
        r = _l44_drv_ok(f(graph, n))
        if len(r) == 5:
            return list(r[1]), list(r[2]), list(r[3])
        return list(r[1]), list(r[2]), [None] * len(r[1])
    raise RuntimeError("no cuGraphGetEdges")


def _l44_add_edge(graph, a, b, ed):
    import cuda.bindings.driver as drv

    for name in ("cuGraphAddDependencies", "cuGraphAddDependencies_v2"):
        f = getattr(drv, name, None)
        if f is None:
            continue
        try:
            return _l44_drv_ok(f(graph, [a], [b], [ed] if ed is not None else None, 1))
        except TypeError:
            return _l44_drv_ok(f(graph, [a], [b], 1))
    raise RuntimeError("no cuGraphAddDependencies")


def l44_lowm_drop_fc2(g, full_edge=None):
    """Remove from torch CUDAGraph `g` (captured with keep_graph=True, not instantiated) every FC2 cubin kernel node whose
    successors are all moe_lowm_fc2 nodes; each predecessor -> successor pair keeps the predecessor's edge data (PDL),
    or a plain edge with full_edge. Returns (removed, lowm nodes)."""
    import cuda.bindings.driver as drv

    full_edge = _L44_LOWM_FULL_EDGE if full_edge is None else full_edge
    graph = drv.CUgraph(g.raw_cuda_graph())
    n = _l44_drv_ok(drv.cuGraphGetNodes(graph, 0))[-1]
    nodes = list(_l44_drv_ok(drv.cuGraphGetNodes(graph, n))[1])
    names = {int(x): _l44_node_name(x) for x in nodes}
    lowm = {k for k, v in names.items() if "MoeLowMFc2" in v}
    if not lowm:
        return 0, 0
    fr, to, ed = _l44_edges(graph)
    ins, outs = {}, {}
    for a, b, d in zip(fr, to, ed):
        ins.setdefault(int(b), []).append((a, d))
        outs.setdefault(int(a), []).append(b)
    removed = 0
    for x in nodes:
        succ = outs.get(int(x), [])
        if not names[int(x)].startswith("bmm_Bfloat16") or not succ or any(int(s) not in lowm for s in succ):
            continue
        _l44_drv_ok(drv.cuGraphDestroyNode(x))
        for p, pe in ins.get(int(x), []):
            for s in succ:
                _l44_add_edge(graph, p, s, None if full_edge else pe)
        removed += 1
    return removed, len(lowm)


def lowm_fc2_begin():
    """FullCudaGraphBackend.capture_one: returns whether to capture with keep_graph=True; enables lowm for this shape."""
    if not (_MOE_LOWM_FC2 and _L44_LOWM_TK):
        return False
    _L44_STATE["lowm_ctx"] = True
    _L44_STATE["lowm_cap"] = 0
    return True


def lowm_fc2_end(g, shape_key):
    _L44_STATE["lowm_ctx"] = False
    calls = _L44_STATE.get("lowm_cap", 0)
    removed, nlowm = l44_lowm_drop_fc2(g) if calls else (0, 0)
    g.instantiate()
    if calls or ("lowm_graph0",) not in _L44_LOGGED:
        _L44_LOGGED.add(("lowm_graph0",))
        logger.info("L44 lowm graph %s: lowm calls %d, lowm nodes %d, FC2 nodes removed %d, full_edge=%s", shape_key, calls,
                    nlowm, removed, _L44_LOWM_FULL_EDGE)


def _l44_installed_note():
    if "installed" not in _L44_LOGGED:  # logged on the first call: at import time the worker may not have a log handler yet
        _L44_LOGGED.add("installed")
        logger.info("L44 front installed: d2 rows=%s tactics=%s routed rows=%s tactics=%s check=%s", sorted(_L44_D2_ROWS),
                    _L44_TAC, sorted(_L44_R_ROWS), _L44_R_TAC, _L44_D2_CHECK)


def _l44_d2_install():
    import flashinfer.fused_moe as ffm

    orig = ffm.trtllm_fp4_block_scale_moe
    orig_r = ffm.trtllm_fp4_block_scale_routed_moe

    def trtllm_fp4_block_scale_moe(*args, **kw):
        _l44_installed_note()
        if _L44_D2_CHECK:
            _l44_check_print()
        logits = kw.get("routing_logits")
        res = None
        if not args and logits is not None and _L44_D2_ROWS:
            res = _l44_front_moe("route front", _L44_D2_ROWS, _L44_TAC, kw, logits, orig)
        return orig(*args, **kw) if res is None else res

    def trtllm_fp4_block_scale_routed_moe(*args, **kw):
        _l44_installed_note()
        ids = kw.get("topk_ids")
        res = None
        if not args and isinstance(ids, torch.Tensor) and _L44_R_ROWS:
            res = _l44_front_moe("routed front", _L44_R_ROWS, _L44_R_TAC, kw, ids, orig_r)
        if isinstance(ids, torch.Tensor):
            from sglang.srt.layers.q38_dp import pack_gather as _pg

            rk = _pg.RANKED.pop(ids.data_ptr(), None)
            if rk is not None:
                _l44_ranked_drop(rk, ids.shape[0], "not offered to the route front")
            if ids.data_ptr() in _pg.FX_PTRS:
                _pg.FX_PENDING[0] = None  # consumed: by the FX front (re-arms) or below
            if res is None and ids.data_ptr() in _pg.FX_PTRS:
                # MOED5 FX: no FX front took these ids; stock routing reads them, then they are re-armed for the next
                # FX pack (an armed word left real would be read as the next layer's routing)
                out = orig_r(*args, **kw)
                ids.fill_(_pg._NZ_WORD)
                _l44_not_taken(ids.shape[0], "FX ids re-armed after stock routing", "routed front")
                return out
        return orig_r(*args, **kw) if res is None else res

    ffm.trtllm_fp4_block_scale_moe = trtllm_fp4_block_scale_moe
    ffm.trtllm_fp4_block_scale_routed_moe = trtllm_fp4_block_scale_routed_moe
    if _L44_D2_CHECK:
        _l44_pin_install()


def _l44_ranked_drop(rk, rows, why):
    """P': a ranked pack launch whose counts no D3 route call consumed; zero them for the next launch on that slot."""
    rk[2].zero_()
    _l44_not_taken(rows, "P' counts zeroed: " + why, "routed front")


def _l44_not_taken(rows, why, form="route front"):
    if (form, rows, why) not in _L44_LOGGED:
        _L44_LOGGED.add((form, rows, why))
        logger.info("L44 D2 %s not taken: rows=%d %s", form, rows, why)


def _l44_d2_count(rows, nl, off, tile, config, form):
    n = _L44_STATE.get(("d2count", form, rows), 0) + 1
    _L44_STATE[("d2count", form, rows)] = n
    cap = torch.cuda.is_current_stream_capturing()
    if cap and ("cap", form, rows) not in _L44_LOGGED:  # first call recorded into a CUDA graph at this row count
        _L44_LOGGED.add(("cap", form, rows))
        n = -n
    if n in (1, 48, 51) or n < 0:
        logger.info("L44 D2 %s engaged: rows=%d local=%d offset=%d tile=%d config=%d calls=%d capturing=%s", form, rows, nl,
                    off, tile, config, abs(n), cap)


def _l44_pin_install():
    from flashinfer.autotuner import AutoTuner

    if _L44_STATE.get("pin_installed"):
        return
    _L44_STATE["pin_installed"] = True
    orig_choose = AutoTuner.choose_one

    def choose_one(self, custom_op, runners, *a, **k):
        if _L44_PIN and custom_op == "flashinfer::trtllm_fp4_block_scale_moe":
            return runners[0], list(_L44_PIN[-1])
        return orig_choose(self, custom_op, runners, *a, **k)

    AutoTuner.choose_one = choose_one


def _l44_ep_tiles_install():
    # FlashInfer 0.7.2 sizes tile candidates from num_tokens * top_k / num_local_experts, ep times too high under a2a-none EP,
    # so tiles 8-32 are never offered at DEP8; also list the tactics for this rank's share of the rows (ibc MT, kept installed).
    from flashinfer.fused_moe.backends.trtllm.sm100_runner import MoERunner
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

    stock = MoERunner.get_valid_tactics

    def get_valid_tactics(self, inputs, profile):
        tactics = stock(self, inputs, profile)
        hs = MoeRunnerInputs.from_list(inputs).hidden_states
        n = hs.shape[0]
        local = -(-n * self.num_local_experts // self.num_experts)
        if self.num_fused_shared_experts or local >= n:
            return tactics
        scaled = list(inputs)
        scaled[next(j for j, x in enumerate(inputs) if x is hs)] = hs[:local]
        seen = {tuple(int(v) for v in t) for t in tactics}
        extra = [t for t in stock(self, scaled, profile) if tuple(int(v) for v in t) not in seen]
        if extra and ("ep_tiles", n) not in _L44_LOGGED:  # logged at call time: at import the worker may have no log handler
            _L44_LOGGED.add(("ep_tiles", n))
            logger.info("L44 EP tiles engaged: rows=%d local=%d +%d tactics, tiles %s", n, self.num_local_experts, len(extra),
                        sorted({int(t[0]) for t in extra}))
        return list(tactics) + extra

    MoERunner.get_valid_tactics = get_valid_tactics


if os.environ.get("SGLANG_Q38_MOE_ROUTE_FRONT_EP_TILES") == "1":
    _l44_ep_tiles_install()
if _L44_D2_ROWS or _L44_R_ROWS:
    _l44_d2_install()
