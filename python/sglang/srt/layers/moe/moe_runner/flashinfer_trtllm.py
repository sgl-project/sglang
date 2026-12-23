from __future__ import annotations

import contextvars
import functools
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generator, NamedTuple, Optional, cast

import torch
from packaging.version import Version
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe import (
    fp8_block_decode_moe,
    mxfp4_decode_moe,
    mxfp4_prefill_moe,
)
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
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
from sglang.srt.layers.dp_attention import (
    deployment_attn_dp_size,
    is_allocation_symmetric,
)
from sglang.srt.layers.moe import route_quant_handoff
from sglang.srt.layers.moe.flashinfer_trtllm_moe import (
    trtllm_fp8_block_scale_moe_out_wrapper,
    trtllm_fp8_block_scale_routed_moe_out_wrapper,
    trtllm_fp8_per_tensor_scale_moe_wrapper,
    trtllm_fp8_per_tensor_scale_routed_moe_out_wrapper,
)
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.moe_runner.cuda_moe_sm100 import run_cuda_mxfp4_moe
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_forward,
    get_parallel,
    get_resources,
    get_schedule,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils.device import is_flashinfer_available
from sglang.srt.utils.log_utils import print_info_once
from sglang.srt.utils.triton_utils import next_power_of_2

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

logger = __import__("logging").getLogger(__name__)

_deferred_finalize_enabled: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "flashinfer_trtllm_deferred_finalize_enabled", default=False
)
_deferred_finalize_shared_mxfp8: contextvars.ContextVar[
    Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
] = contextvars.ContextVar(
    "flashinfer_trtllm_deferred_finalize_shared_mxfp8", default=None
)

_TRTLLM_MOE_PDL_MAX_TOKENS = envs.SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS.get()


def trtllm_moe_enable_pdl(num_tokens: int) -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return (
        not get_forward().sp_active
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
    shared_mxfp8: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
) -> Generator[None, None, None]:
    token = _deferred_finalize_enabled.set(enabled)
    sh_token = _deferred_finalize_shared_mxfp8.set(shared_mxfp8 if enabled else None)
    try:
        yield
    finally:
        _deferred_finalize_shared_mxfp8.reset(sh_token)
        _deferred_finalize_enabled.reset(token)


def is_deferred_finalize_enabled() -> bool:
    return _deferred_finalize_enabled.get()


def finalize_flashinfer_trtllm_deferred_output(
    deferred_output: FlashInferTrtllmDeferredFinalizeOutput,
    shared_output: Optional[torch.Tensor],
) -> torch.Tensor:
    out = None
    if is_symmetric_memory_enabled() and is_allocation_symmetric():
        num_tokens = deferred_output.expert_weights.shape[0]
        hidden_dim = (
            shared_output.shape[1]
            if shared_output is not None
            else deferred_output.gemm2_out.shape[1]
        )
        with use_symmetric_memory(get_parallel().tp_group, disabled=False):
            out = torch.empty(
                num_tokens,
                hidden_dim,
                dtype=torch.bfloat16,
                device=deferred_output.gemm2_out.device,
            )
    return moe_finalize_fuse_shared(
        deferred_output.gemm2_out,
        deferred_output.expanded_idx_to_permuted_idx,
        deferred_output.expert_weights,
        shared_output,
        deferred_output.top_k,
        enable_pdl=trtllm_moe_enable_pdl(deferred_output.expert_weights.shape[0]),
        out=out,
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


def _finalize_in_order(result, *, top_k: int, out: torch.Tensor) -> torch.Tensor:
    """Sum FlashInfer's ``do_finalize=False`` outputs into ``out``, adding the
    top-k terms in the same order whatever the batch size."""
    deferred = _make_deferred_finalize_output(result, top_k=top_k)
    num_tokens = out.shape[0]
    return moe_finalize_fuse_shared(
        deferred.gemm2_out.view(-1, deferred.gemm2_out.shape[-1]),
        deferred.expanded_idx_to_permuted_idx.view(-1)[: num_tokens * top_k],
        deferred.expert_weights.view(-1, top_k)[:num_tokens],
        None,
        top_k,
        enable_pdl=trtllm_moe_enable_pdl(num_tokens),
        out=out,
    )


def round_up_to_multiple(x: int, m: int) -> int:
    """Round up *x* to the nearest multiple of *m*."""
    return (x + m - 1) // m * m


if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

if is_flashinfer_available():
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize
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


_FP4_MXFP8_TILE_NS = (8, 16, 32, 64, 128, 192, 256)


def _trtllm_moe_default_tile_n(
    num_tokens: int, top_k: int, num_local_experts: int
) -> int:
    # Must match FlashInfer's selectDefaultTileN: FlashInfer 0.7.2 runs a
    # [tile, -1] tactic at its own default tile, not at the tile it is given.
    tiles = _FP4_MXFP8_TILE_NS
    average = num_tokens * top_k / num_local_experts
    i = next((i for i, t in enumerate(tiles) if t >= average), len(tiles) - 1)
    return tiles[max(i - 1, 0)]


@functools.cache
def _flashinfer_lacks_sm107_moe_fixes(device: torch.device) -> bool:
    # FlashInfer < 0.7.3 has no FP4 tile-192 kernels and no MoE PDL on SM107
    # (flashinfer-ai/flashinfer#6271, #6788); drop once the pin is >= 0.7.3.
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    import flashinfer

    return Version(flashinfer.__version__) < Version("0.7.3")


def _trtllm_mxfp4_moe_runner(
    weights: Any,
    *,
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_experts: int,
    local_expert_offset: int,
    num_local_experts: int,
    intermediate_size: int,
    expert_weights_dtype: torch.dtype,
):
    # NOTE(nvpohanh): Must match the routed call in
    # _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen so the autotuner returns
    # the same tactic, hence the same GEMM kernels and tile.
    from flashinfer.fused_moe import core as fi_moe_core
    from flashinfer.fused_moe.backends.trtllm import MoERunner
    from flashinfer.tllm_enums import (
        ActivationType,
        DtypeTrtllmGen,
        Fp8QuantizationType,
        RoutingInputMode,
        RoutingMethodType,
        WeightLayout,
        deduce_trtllm_gen_tensor_dtype,
    )

    routing_input_mode = (
        RoutingInputMode.PackedPrecomputed
        if expert_weights_dtype == torch.bfloat16
        else RoutingInputMode.UnpackedPrecomputed
    )
    runner = MoERunner(
        fi_moe_core.get_trtllm_moe_sm100_module().moe_op,
        top_k=top_k,
        num_local_experts=num_local_experts,
        dtype_act=DtypeTrtllmGen.MxE4m3,
        dtype_weights=deduce_trtllm_gen_tensor_dtype(
            weights.w13_weight, weights.w13_weight_scale
        ),
        fp8_quantization_type=Fp8QuantizationType.NoneFp8,
        hidden_size=hidden_size,
        hidden_size_output=hidden_size,
        intermediate_size=intermediate_size,
        activation_type=ActivationType.Situ.value,
        weight_layout=WeightLayout.MajorK,
        use_shuffled_weight=True,
        use_per_token_scaling=False,
        num_experts=num_experts,
        num_fused_shared_experts=0,
    )
    enable_pdl = trtllm_moe_enable_pdl(num_tokens)
    runner_kwargs = {
        "routing_input_mode": routing_input_mode,
        "num_experts": num_experts,
        "routing_bias": None,
        "gemm1_weights": weights.w13_weight,
        "gemm1_weights_scale": weights.w13_weight_scale,
        "gemm1_bias": None,
        "gemm1_alpha": weights.gemm1_alpha,
        "gemm1_beta": weights.gemm1_clamp_limit,
        "gemm1_clamp_limit": None,
        "gemm2_weights": weights.w2_weight,
        "gemm2_weights_scale": weights.w2_weight_scale,
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
        "n_group": None,
        "topk_group": None,
        "local_expert_offset": local_expert_offset,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.TopK.value,
        "enable_pdl": enable_pdl,
        "do_finalize": True,
        "activation_type": ActivationType.Situ.value,
        "num_fused_shared_experts": 0,
        "norm_topk_prob": True,
        "routing_replay_out": None,
        "valid_hidden_size": None,
        "valid_intermediate_size": None,
    }
    return runner, runner_kwargs


def select_trtllm_routed_body(
    layer: Module, x: torch.Tensor, top_k: int, expert_weights_dtype: torch.dtype
):
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

    method = layer.quant_method
    if not (
        isinstance(method, Mxfp4MoEMethod)
        and method.uses_trtllm_situ_routed()
        and method.hidden_size == x.shape[-1]
    ) or _flashinfer_lacks_sm107_moe_fixes(x.device):
        return None
    # The CUDA MXFP4 decode/prefill MoE kernels route from the packed top-k themselves.
    if (
        layer.use_cuda_mxfp4_decode_moe and x.shape[0] <= mxfp4_decode_moe.MAX_TOKENS
    ) or (
        layer.use_cuda_mxfp4_prefill_moe
        and layer.num_local_experts == mxfp4_prefill_moe.NUM_EXPERTS
        and layer.moe_ep_rank == 0
        and x.shape[0] <= mxfp4_prefill_moe.MAX_TOKENS
    ):
        return None
    try:
        from flashinfer.autotuner import AutoTuner
        from flashinfer.fused_moe.da_moe import DABody
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
        from flashinfer.tllm_enums import SfLayout
    except ImportError:
        return None
    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None

    num_tokens, hidden_size = x.shape
    device = x.device
    runner, runner_kwargs = _trtllm_mxfp4_moe_runner(
        layer,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        top_k=top_k,
        num_experts=layer.num_experts,
        local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
        num_local_experts=layer.num_local_experts,
        intermediate_size=method.intermediate_size_per_partition,
        expert_weights_dtype=expert_weights_dtype,
    )

    def shaped(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty((1,) * len(shape), dtype=dtype, device=device).expand(*shape)

    moe_inputs = MoeRunnerInputs(
        output=shaped(num_tokens, hidden_size, dtype=torch.bfloat16),
        routing_logits=None,
        topk_ids=shaped(num_tokens, top_k, dtype=torch.int32),
        expert_weights=shaped(num_tokens, top_k, dtype=expert_weights_dtype),
        hidden_states=shaped(num_tokens, hidden_size, dtype=torch.float8_e4m3fn),
        hidden_states_scale=shaped(
            num_tokens, hidden_size // 32, dtype=torch.float8_e4m3fn
        ),
        gemm1_lora_delta=None,
        per_token_scale=None,
    )
    tuning_config = runner._make_tuning_config(
        moe_inputs,
        tune_max_num_tokens=next_power_of_2(num_tokens),
        routing_input_mode=runner_kwargs["routing_input_mode"],
        hidden_states_scale_layout=SfLayout.layout_linear,
        use_cold_l2_cache=True,
        use_cuda_graph=True,
    )
    _, tactic = tuner.choose_one(
        "flashinfer::trtllm_fp4_block_scale_moe",
        [runner],
        tuning_config,
        moe_inputs.to_list(),
        **runner_kwargs,
    )
    # NOTE(nvpohanh): DABody is FlashInfer's (tactic, tile_n) for an MoE body run
    # from prepared metadata; the routing kernel pads to tile_n, so it is fixed here.
    if isinstance(tactic, int):
        tactic = [-1, -1] if tactic == -1 else None
    else:
        try:
            tactic = [int(v) for v in tactic]
        except TypeError:
            tactic = None
    if tactic is None or len(tactic) != 2:
        return None
    if min(tactic) < 0:
        return DABody(
            tactic=-1,
            tile_n=_trtllm_moe_default_tile_n(
                num_tokens, top_k, layer.num_local_experts
            ),
        )
    return DABody(tactic=tactic[1], tile_n=tactic[0])


def _run_trtllm_prepared_routing_moe(
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo,
    topk_ids: torch.Tensor,
    metadata,
    body,
    x_quant: torch.Tensor,
    x_scale: torch.Tensor,
    output: torch.Tensor,
    do_finalize: bool,
) -> list:
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

    runner, runner_kwargs = _trtllm_mxfp4_moe_runner(
        quant_info,
        num_tokens=x_quant.shape[0],
        hidden_size=x_quant.shape[1],
        top_k=topk_ids.shape[1],
        num_experts=quant_info.global_num_experts,
        local_expert_offset=quant_info.local_expert_offset,
        num_local_experts=quant_info.local_num_experts,
        intermediate_size=quant_info.intermediate_size_per_partition,
        expert_weights_dtype=metadata.expert_weights.dtype,
    )
    inputs = MoeRunnerInputs(
        output=output,
        routing_logits=None,
        topk_ids=topk_ids,
        expert_weights=metadata.expert_weights,
        hidden_states=x_quant,
        hidden_states_scale=x_scale,
        gemm1_lora_delta=None,
        per_token_scale=None,
    ).to_list()
    runner_kwargs["do_finalize"] = do_finalize
    tactic = [body.tile_n, body.tactic]
    routing_metadata = list(metadata.tensors())
    workspace = runner.forward(
        inputs,
        tactic=tactic,
        do_preparation=True,
        da_routing_metadata=routing_metadata,
        **runner_kwargs,
    )
    return runner.forward(
        inputs,
        tactic=tactic,
        da_routing_metadata=routing_metadata,
        da_body_workspace=workspace,
        **runner_kwargs,
    )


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

    # Every expert takes the same row permutation, so permute the whole stack;
    # block_scale_interleave swizzles a 3D input expert by expert.
    w13_row_indices = reorder_row_indices.index_select(0, w13_shuffle_row_indices)
    w13_scale_row_indices = reorder_row_indices.index_select(
        0, w13_scale_shuffle_row_indices
    )
    w13_shuffled_u8 = w13_weight_u8.index_select(1, w13_row_indices)
    w2_shuffled_u8 = w2_weight_u8.index_select(1, w2_shuffle_row_indices)
    w13_scale_shuffled = block_scale_interleave(
        w13_scale.reshape(num_experts, gate_up_dim, -1)
        .index_select(1, w13_scale_row_indices)
        .contiguous()
    ).reshape_as(w13_scale)
    w2_scale_shuffled = block_scale_interleave(
        w2_scale.reshape(num_experts, hidden_size, -1)
        .index_select(1, w2_scale_shuffle_row_indices)
        .contiguous()
    ).reshape_as(w2_scale)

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


def _unpack_deepgemm_ue8m0_to_mxfp8(scale_i32: torch.Tensor, k: int) -> torch.Tensor:
    """Unpack DeepGEMM packed UE8M0 int32 [N, ceil(K/512)] into MXFP8 uint8 [N, K//32]."""
    scale_u8 = (
        scale_i32.contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .view(scale_i32.shape[0], -1)[:, : k // 128]
    )
    return scale_u8.repeat_interleave(4, dim=-1).contiguous()


@dataclass
class FlashInferTrtllmFusedSharedDeferredOutput(FlashInferTrtllmDeferredFinalizeOutput):
    shared_output: Optional[torch.Tensor] = None


def _shared_scale_to_mxfp8_u8(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    if scale.dtype == torch.int32:
        return _unpack_deepgemm_ue8m0_to_mxfp8(scale, k)
    assert scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
    return scale.contiguous().view(torch.uint8).reshape(n, k // 32)


def pack_shared_expert_block_fp8_for_mxfp8_moe(
    gate_up_weight: torch.Tensor,
    gate_up_scale_inv: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Losslessly pack a DeepGEMM UE8M0 block-128 or native 1x32 MXFP8 shared MLP into
    the TRT-LLM MXFP8 layout consumed by ``fp8_block_decode_moe_fused_shared``:
    ``gate_up`` flipped from ``[gate; up]`` to ``[up; gate]``, row-interleaved for
    gated activation, shuffled for transposed MMA, and ``block_scale_interleave``d.
    """
    from flashinfer import block_scale_interleave
    from flashinfer.fused_moe.core import (
        get_reorder_rows_for_gated_act_gemm_row_indices,
    )
    from flashinfer.utils import (
        get_shuffle_matrix_a_row_indices,
        get_shuffle_matrix_sf_a_row_indices,
    )

    hidden_size, inter = int(down_weight.shape[0]), int(down_weight.shape[1])
    gate_up_dim = 2 * inter
    assert gate_up_weight.shape == (gate_up_dim, hidden_size)
    s13_u8 = _shared_scale_to_mxfp8_u8(gate_up_scale_inv, gate_up_dim, hidden_size)
    s2_u8 = _shared_scale_to_mxfp8_u8(down_scale_inv, hidden_size, inter)

    # Flip [gate; up] -> [up; gate] to match fp8_block_decode_moe's kMx convention.
    w13_ug = (
        gate_up_weight.contiguous()
        .view(torch.uint8)
        .reshape(2, inter, hidden_size)
        .flip(dims=[0])
        .reshape(gate_up_dim, hidden_size)
        .contiguous()
    )
    s13_ug = (
        s13_u8.reshape(2, inter, hidden_size // 32)
        .flip(dims=[0])
        .reshape(gate_up_dim, hidden_size // 32)
        .contiguous()
    )
    w2_u8 = down_weight.contiguous().view(torch.uint8)

    epilogue_tile_m = 128
    cache_key = (
        gate_up_dim,
        hidden_size,
        inter,
        s13_ug.shape[-1],
        s2_u8.shape[-1],
        epilogue_tile_m,
        (w13_ug.device.type, w13_ug.device.index),
        (w2_u8.device.type, w2_u8.device.index),
        (s13_ug.device.type, s13_ug.device.index),
        (s2_u8.device.type, s2_u8.device.index),
    )
    cache = _flashinfer_trtllm_shuffle_row_indices_cache_mxfp8.get(cache_key)
    if cache is None:
        cache = {
            "reorder_row_indices": get_reorder_rows_for_gated_act_gemm_row_indices(
                w13_ug
            ).to(w13_ug.device),
            "w13_shuffle_row_indices": get_shuffle_matrix_a_row_indices(
                w13_ug, epilogue_tile_m
            ).to(w13_ug.device),
            "w2_shuffle_row_indices": get_shuffle_matrix_a_row_indices(
                w2_u8, epilogue_tile_m
            ).to(w2_u8.device),
            "w13_scale_shuffle_row_indices": get_shuffle_matrix_sf_a_row_indices(
                s13_ug, epilogue_tile_m
            ).to(s13_ug.device),
            "w2_scale_shuffle_row_indices": get_shuffle_matrix_sf_a_row_indices(
                s2_u8, epilogue_tile_m
            ).to(s2_u8.device),
        }
        _flashinfer_trtllm_shuffle_row_indices_cache_mxfp8[cache_key] = cache

    reorder_row_indices = cache["reorder_row_indices"]
    w13_interleaved = w13_ug.index_select(0, reorder_row_indices)
    s13_interleaved = s13_ug.index_select(0, reorder_row_indices)

    w13_shuffled = (
        w13_interleaved.index_select(0, cache["w13_shuffle_row_indices"])
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    w2_shuffled = (
        w2_u8.index_select(0, cache["w2_shuffle_row_indices"])
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    s13_shuffled = (
        block_scale_interleave(
            s13_interleaved.index_select(0, cache["w13_scale_shuffle_row_indices"])
        )
        .reshape(gate_up_dim, hidden_size // 32)
        .contiguous()
    )
    s2_shuffled = (
        block_scale_interleave(
            s2_u8.index_select(0, cache["w2_scale_shuffle_row_indices"])
        )
        .reshape(hidden_size, inter // 32)
        .contiguous()
    )
    return w13_shuffled, s13_shuffled, w2_shuffled, s2_shuffled


_SHARED_EXPERT_MXFP8_CACHE: dict[
    tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}

_FUSED_SHARED_MXFP8_WEIGHT_UPDATE_ERROR = (
    "Online weight updates are not supported while fused shared-expert MXFP8 "
    "decode weights are active: the packed shared-expert cache and captured "
    "CUDA graphs retain copied shared weights. Reload the model or select a "
    "different --moe-runner-backend to allow online weight updates."
)


def mark_fused_shared_mxfp8_weight_cache_error(target) -> None:
    if (
        target is not None
        and getattr(target, "_derived_weight_cache_error", None) is None
    ):
        target._derived_weight_cache_error = _FUSED_SHARED_MXFP8_WEIGHT_UPDATE_ERROR


def get_or_pack_shared_expert_mxfp8(
    gate_up_weight: torch.Tensor,
    gate_up_scale_inv: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale_inv: torch.Tensor,
    *,
    allow_pack: bool = True,
    owners: tuple = (),
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Return cached TRT-LLM MXFP8-packed shared-expert weights, sharing storage
    across weight-aliased layers (e.g. GLM-loop). Online weight updates are
    rejected at startup via ``_derived_weight_cache_error``."""
    for owner in owners:
        mark_fused_shared_mxfp8_weight_cache_error(owner)
    key = (
        gate_up_weight.data_ptr(),
        gate_up_scale_inv.data_ptr(),
        down_weight.data_ptr(),
        down_scale_inv.data_ptr(),
        gate_up_weight._version,
        gate_up_scale_inv._version,
        down_weight._version,
        down_scale_inv._version,
        gate_up_weight.shape,
        down_weight.shape,
        (gate_up_weight.device.type, gate_up_weight.device.index),
    )
    cached = _SHARED_EXPERT_MXFP8_CACHE.get(key)
    if cached is not None or not allow_pack:
        return cached
    packed = pack_shared_expert_block_fp8_for_mxfp8_moe(
        gate_up_weight, gate_up_scale_inv, down_weight, down_scale_inv
    )
    _SHARED_EXPERT_MXFP8_CACHE[key] = packed
    return packed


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

    The kernels require a hidden size that is a multiple of 256, and of 512
    for the per-token (dynamic activation scale) non-gated variant. A
    misaligned hidden size runs without error but returns wrong outputs.
    """
    if use_per_token_activation and not is_gated:
        return 512
    return 256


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
        tune_max_num_tokens=next_power_of_2(a_q.shape[0]),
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
        # DeepSeekV3 routing picks experts from sigmoid(logits) + bias; keep the
        # gate's FP32 logits so close scores aren't rounded together in BF16.
        routing_logits = topk_output.router_logits
        if quant_info.routing_method_type != RoutingMethodType.DeepSeekV3:
            routing_logits = routing_logits.to(torch.bfloat16)
        result = trtllm_fp8_per_tensor_scale_moe_wrapper(
            routing_logits=routing_logits,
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


def localize_fp8_block_decode_experts(layer: torch.nn.Module) -> None:
    """Homes experts [0, E / 2) and [E / 2, E) of the block-FP8 W13 / W2 in the two
    locality domains (same layout, so the TRT-LLM fallback reads them unchanged) and
    hands the CUDA decode kernel the SM -> domain map. No-op without localization, and
    off SM107 (measured neutral to slower on SM103, where interleaved pages already
    stream near the local rate), under --enable-memory-saver (the per-domain pages
    are cuMemCreate allocations its release / resume cannot see), and for weights the
    offloader parked on the host or on meta (--offload-mode)."""
    from sglang.kernels.arch import current_arch

    if not current_arch().is_sm(10, 7):
        return
    if get_exec().features.enable_memory_saver:
        print_info_once(
            "flashinfer_trtllm_fp8_block_decode: experts not localized "
            "(--enable-memory-saver)"
        )
        return
    try:
        from deep_gemm import locality_domain
    except ImportError:
        return
    if (
        not locality_domain.is_localization_available()
        or locality_domain.get_num_locality_domains() != 2
    ):
        return
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    if not (w13.is_cuda and w2.is_cuda):
        return
    granularity = locality_domain.get_granularity()
    if w13.shape[0] % 2 != 0 or any(
        w.numel() * w.element_size() // 2 % granularity != 0 for w in (w13, w2)
    ):
        print_info_once(
            "flashinfer_trtllm_fp8_block_decode: experts not localized (shape)"
        )
        return
    layer.w13_weight.data, layer.w2_weight.data = (
        fp8_block_decode_moe.localize_fp8_block_experts(w13, w2)
    )
    layer.w13_weight.fp8_block_sm_domain = locality_domain.get_sm_locality_domains()
    del w13, w2
    torch.cuda.empty_cache()


def _try_cuda_fp8_block_decode_moe(
    hidden_states: torch.Tensor,
    topk_output,
    quant_info: FlashInferTrtllmFp8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> Optional[FlashInferTrtllmDeferredFinalizeOutput]:
    """Return deferred local expert rows on a supported CUDA decode layout.

    The explicit block-FP8 backend uses its native layout. On SM100 the standard
    backend can also use the small-M MXFP8 specialization for compatible shapes.
    """
    from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend

    backend = get_moe_runner_backend()
    native_mx = (
        backend == MoeRunnerBackend.FLASHINFER_TRTLLM
        and quant_info.use_mxfp8
        and envs.SGLANG_ENABLE_SM100_MXFP8_DECODE_MOE.get()
        and quant_info.global_num_experts == 256
        and quant_info.local_num_experts == 32
        and quant_info.intermediate_size == 2048
        and hidden_states.shape[1] == 6144
        and 16 <= hidden_states.shape[0] <= 96
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and current_arch().is_sm(10, 0)
        and quant_info.gemm1_alpha is None
        and quant_info.gemm1_beta is None
        and quant_info.gemm1_clamp_limit is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
    )
    if not native_mx and not backend.is_flashinfer_trtllm_fp8_block_decode():
        return None
    if native_mx:
        import flashinfer
        from flashinfer.autotuner import AutoTuner

        if (
            Version(flashinfer.__version__) != Version("0.7.4")
            or AutoTuner.get().is_tuning_mode
        ):
            return None

    routing = _get_routing_for_flashinfer_routed(topk_output, promote_half_scores=True)
    packed = not isinstance(routing, tuple)
    ids = routing if packed else routing[0]
    num_tokens, hidden = hidden_states.shape
    if native_mx and (packed or ids.shape[1] != 8 or ids.data_ptr() % 16):
        return None
    # The ordinary MXFP8 path always supplies shuffled TRT-LLM weights.
    trtllm_layout = native_mx or getattr(
        quant_info.w13_weight, "mxfp8_trtllm_layout", False
    )
    mismatch = None
    if quant_info.weight_block_k != (32 if trtllm_layout else 128):
        mismatch = f"weight block {quant_info.weight_block_k}"
    elif (
        runner_config.activation != "silu"
        or not runner_config.is_gated
        or runner_config.gemm1_alpha is not None
        or runner_config.gemm1_beta is not None
    ):
        mismatch = (
            f"activation {runner_config.activation} (gated {runner_config.is_gated}) "
            "with alpha / beta"
        )
    elif hidden_states.dtype != torch.bfloat16:
        mismatch = f"{hidden_states.dtype} activations"
    elif not fp8_block_decode_moe.is_supported_arch():
        mismatch = "not SM100 / SM103 / SM107"
    elif not fp8_block_decode_moe.is_supported_shape(
        quant_info.local_num_experts, ids.shape[1], hidden, quant_info.intermediate_size
    ):
        mismatch = "shape not supported"
    if mismatch is not None:
        print_info_once(
            f"flashinfer_trtllm_fp8_block_decode: CUDA decode kernel not used ({mismatch})"
        )
        return None
    if num_tokens > fp8_block_decode_moe.MAX_TOKENS:
        return None
    if native_mx:
        print_info_once(
            "Using SM100 fused MXFP8 decode MoE for 16-96 rows, 32 local experts."
        )
    limit = runner_config.gemm1_clamp_limit
    if limit is None:
        limit = runner_config.swiglu_limit
    shared_mxfp8 = _deferred_finalize_shared_mxfp8.get()
    if shared_mxfp8 is not None and trtllm_layout and limit is None:
        sh_w13, sh_w13_scale, sh_w2, sh_w2_scale = shared_mxfp8
        gemm2_out, expanded_idx, packed_weights, shared_output = (
            fp8_block_decode_moe.fp8_block_decode_moe_fused_shared(
                hidden_states,
                ids if ids.dtype == torch.int32 else ids.to(torch.int32),
                quant_info.w13_weight,
                quant_info.w13_weight_scale_inv,
                quant_info.w2_weight,
                quant_info.w2_weight_scale_inv,
                sh_w13,
                sh_w13_scale,
                sh_w2,
                sh_w2_scale,
                swiglu_limit=limit,
                expert_offset=quant_info.local_expert_offset,
                packed=packed,
            )
        )
    else:
        shared_output = None
        gemm2_out, expanded_idx, packed_weights = (
            fp8_block_decode_moe.fp8_block_decode_moe(
                hidden_states,
                ids if ids.dtype == torch.int32 else ids.to(torch.int32),
                quant_info.w13_weight,
                quant_info.w13_weight_scale_inv,
                quant_info.w2_weight,
                quant_info.w2_weight_scale_inv,
                swiglu_limit=limit,
                expert_offset=quant_info.local_expert_offset,
                packed=packed,
                sm_domain=getattr(quant_info.w13_weight, "fp8_block_sm_domain", None),
                mx=trtllm_layout,
                flashinfer_quant=native_mx,
            )
        )
    if shared_output is not None:
        return FlashInferTrtllmFusedSharedDeferredOutput(
            gemm2_out=gemm2_out,
            expert_weights=packed_weights if packed else routing[1],
            expanded_idx_to_permuted_idx=expanded_idx,
            top_k=ids.shape[1],
            shared_output=shared_output,
        )
    return FlashInferTrtllmDeferredFinalizeOutput(
        gemm2_out=gemm2_out,
        expert_weights=packed_weights if packed else routing[1],
        expanded_idx_to_permuted_idx=expanded_idx,
        top_k=ids.shape[1],
    )


def _try_cuda_fp8_block_decode_moe_fused_router(
    hidden_states: torch.Tensor,
    topk_output,
    quant_info: FlashInferTrtllmFp8MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> Optional[FlashInferTrtllmDeferredFinalizeOutput]:
    """Fused AOT-numerics biased sigmoid router + fp8_block_decode_moe."""
    from sglang.srt.layers.moe.utils import get_moe_runner_backend

    if not get_moe_runner_backend().is_flashinfer_trtllm_fp8_block_decode():
        return None
    if (
        topk_output.num_token_non_padded is not None
        or topk_output.expert_location_dispatch_info is not None
    ):
        return None
    topk_config = topk_output.topk_config
    correction_bias = topk_config.correction_bias
    router_logits = topk_output.router_logits
    num_tokens, hidden = hidden_states.shape
    trtllm_layout = getattr(quant_info.w13_weight, "mxfp8_trtllm_layout", False)
    shared_mxfp8 = _deferred_finalize_shared_mxfp8.get()
    is_packed_ka = router_logits.dtype == torch.int64
    max_router_tokens = (
        fp8_block_decode_moe.PACKED_ROUTER_MAX_TOKENS
        if is_packed_ka
        else fp8_block_decode_moe.FUSED_ROUTER_MAX_TOKENS
    )
    if (
        num_tokens <= 0
        or num_tokens > max_router_tokens
        or hidden_states.dtype != torch.bfloat16
        or not topk_config.aot_gate_numerics
        or topk_config.scoring_func != "sigmoid"
        or topk_config.num_expert_group not in (None, 1)
        or topk_config.shared_experts.num_fused_shared_experts != 0
        or correction_bias is None
        or correction_bias.ndim != 1
        or router_logits.ndim != 2
        or router_logits.shape[0] != num_tokens
        or router_logits.shape[1] != quant_info.local_num_experts
        or router_logits.dtype not in (torch.float32, torch.bfloat16, torch.int64)
        or router_logits.stride(1) != 1
        or quant_info.local_expert_offset != 0
        or quant_info.weight_block_k != (32 if trtllm_layout else 128)
        or runner_config.activation != "silu"
        or not runner_config.is_gated
        or runner_config.gemm1_alpha is not None
        or runner_config.gemm1_beta is not None
        or not fp8_block_decode_moe.is_supported_arch()
        or not fp8_block_decode_moe.is_fused_router_supported_shape(
            quant_info.local_num_experts,
            topk_config.top_k,
            hidden,
            quant_info.intermediate_size,
        )
    ):
        return None
    limit = runner_config.gemm1_clamp_limit
    if limit is None:
        limit = runner_config.swiglu_limit
    if is_packed_ka and not (
        shared_mxfp8 is not None
        and trtllm_layout
        and limit is None
        and fp8_block_decode_moe.is_packed_router_supported_shape(
            quant_info.local_num_experts,
            topk_config.top_k,
            hidden,
            quant_info.intermediate_size,
        )
    ):
        return None
    bias_fp32 = (
        correction_bias
        if correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()
        else correction_bias.to(torch.float32).contiguous()
    )
    routed_scaling_factor = (
        1.0
        if topk_config.routed_scaling_factor is None
        else float(topk_config.routed_scaling_factor)
    )
    if shared_mxfp8 is not None and trtllm_layout and limit is None:
        sh_w13, sh_w13_scale, sh_w2, sh_w2_scale = shared_mxfp8
        if is_packed_ka:
            gemm2_out, expanded_idx, topk_weights, shared_output = (
                fp8_block_decode_moe.fp8_block_decode_moe_packed_router_shared(
                    hidden_states,
                    router_logits,
                    quant_info.w13_weight,
                    quant_info.w13_weight_scale_inv,
                    quant_info.w2_weight,
                    quant_info.w2_weight_scale_inv,
                    sh_w13,
                    sh_w13_scale,
                    sh_w2,
                    sh_w2_scale,
                    top_k=topk_config.top_k,
                    renormalize=bool(topk_config.renormalize),
                    routed_scaling_factor=routed_scaling_factor,
                    apply_scale=bool(topk_config.apply_routed_scaling_factor_on_output),
                    swiglu_limit=limit,
                    expert_offset=quant_info.local_expert_offset,
                )
            )
        else:
            gemm2_out, expanded_idx, topk_weights, shared_output = (
                fp8_block_decode_moe.fp8_block_decode_moe_fused_router_shared(
                    hidden_states,
                    router_logits,
                    bias_fp32,
                    quant_info.w13_weight,
                    quant_info.w13_weight_scale_inv,
                    quant_info.w2_weight,
                    quant_info.w2_weight_scale_inv,
                    sh_w13,
                    sh_w13_scale,
                    sh_w2,
                    sh_w2_scale,
                    top_k=topk_config.top_k,
                    renormalize=bool(topk_config.renormalize),
                    routed_scaling_factor=routed_scaling_factor,
                    apply_scale=bool(topk_config.apply_routed_scaling_factor_on_output),
                    swiglu_limit=limit,
                    expert_offset=quant_info.local_expert_offset,
                )
            )
    else:
        shared_output = None
        gemm2_out, expanded_idx, topk_weights = (
            fp8_block_decode_moe.fp8_block_decode_moe_fused_router(
                hidden_states,
                router_logits,
                bias_fp32,
                quant_info.w13_weight,
                quant_info.w13_weight_scale_inv,
                quant_info.w2_weight,
                quant_info.w2_weight_scale_inv,
                top_k=topk_config.top_k,
                renormalize=bool(topk_config.renormalize),
                routed_scaling_factor=routed_scaling_factor,
                apply_scale=bool(topk_config.apply_routed_scaling_factor_on_output),
                swiglu_limit=limit,
                expert_offset=quant_info.local_expert_offset,
                sm_domain=getattr(quant_info.w13_weight, "fp8_block_sm_domain", None),
                mx=trtllm_layout,
            )
        )
    if shared_output is not None:
        return FlashInferTrtllmFusedSharedDeferredOutput(
            gemm2_out=gemm2_out,
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=expanded_idx,
            top_k=topk_config.top_k,
            shared_output=shared_output,
        )
    return FlashInferTrtllmDeferredFinalizeOutput(
        gemm2_out=gemm2_out,
        expert_weights=topk_weights,
        expanded_idx_to_permuted_idx=expanded_idx,
        top_k=topk_config.top_k,
    )


# The runner holds no activation or weight tensors. Cache the cubin capability
# check once per device; the caller restricts it to one exact MoE shape.
_sm100_large_mxfp8_runners = {}


def _try_large_mxfp8_prefill(kwargs):
    import flashinfer

    from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend

    x = kwargs["hidden_states"]
    if not (
        envs.SGLANG_OPT_MXFP8_PREFILL_TACTIC.get()
        and get_moe_runner_backend() == MoeRunnerBackend.FLASHINFER_TRTLLM
        and Version(flashinfer.__version__) == Version("0.7.4")
        and torch.cuda.get_device_capability(x.device) == (10, 0)
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None

    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe.backends.trtllm import MoERunner
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
    from flashinfer.tllm_enums import (
        ActivationType,
        DtypeTrtllmGen,
        RoutingInputMode,
        WeightLayout,
    )

    routing = kwargs["topk_ids"]
    if not (
        isinstance(routing, tuple)
        and routing[0].dtype == torch.int32
        and routing[1].dtype == torch.float32
        and kwargs["top_k"] == 8
        and kwargs["num_experts"] == 256
        and kwargs["local_num_experts"] == 32
        and kwargs["intermediate_size"] == 2048
        and kwargs.get("activation_type", ActivationType.Swiglu)
        == ActivationType.Swiglu
        and kwargs["gemm1_alpha"] is None
        and kwargs["gemm1_beta"] is None
        and kwargs["gemm1_clamp_limit"] is None
        and not kwargs["enable_pdl"]
        and not AutoTuner.get().is_tuning_mode
    ):
        return None

    inputs = MoeRunnerInputs(
        output=x.new_empty((x.shape[0], 0), dtype=torch.bfloat16),
        routing_logits=None,
        topk_ids=routing[0],
        expert_weights=routing[1],
        hidden_states=x,
        hidden_states_scale=kwargs["hidden_states_scale"],
        gemm1_lora_delta=None,
        per_token_scale=None,
    ).to_list()
    tactic = (256, 1)
    if x.device not in _sm100_large_mxfp8_runners:
        runner = MoERunner(
            get_trtllm_moe_sm100_module().moe_op,
            top_k=kwargs["top_k"],
            num_local_experts=kwargs["local_num_experts"],
            dtype_act=DtypeTrtllmGen.MxE4m3,
            dtype_weights=DtypeTrtllmGen.MxE4m3,
            fp8_quantization_type=kwargs["fp8_quantization_type"],
            hidden_size=x.shape[1],
            intermediate_size=kwargs["intermediate_size"],
            use_shuffled_weight=True,
            num_experts=kwargs["num_experts"],
        )
        legal = any(tuple(t) == tactic for t in runner.get_valid_tactics(inputs, None))
        _sm100_large_mxfp8_runners[x.device] = runner if legal else None
        print_info_once(
            f"MXFP8 prefill M=65536: using {'tactic (256, 1)' if legal else 'FlashInfer default (tactic unavailable)'}."
        )
    runner = _sm100_large_mxfp8_runners[x.device]
    if runner is None:
        return None
    return runner.forward(
        inputs,
        tactic=list(tactic),
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        weight_layout=WeightLayout.MajorK,
        **kwargs,
    )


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
    # A padding bound alone keeps the in-kernel router: padded rows stay on this rank
    # and the caller drops their outputs.
    if (
        TopKOutputChecker.format_is_bypassed(topk_output)
        and topk_output.needs_select_experts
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

        if defer_finalize and TopKOutputChecker.format_is_bypassed(topk_output):
            deferred = _try_cuda_fp8_block_decode_moe_fused_router(
                hidden_states, topk_output, quant_info, runner_config
            )
            if deferred is not None:
                return StandardCombineInput(hidden_states=deferred)

        if quant_info.use_mxfp8:
            assert quant_info.weight_block_k == 32
            if defer_finalize and use_routed_topk:
                deferred = _try_cuda_fp8_block_decode_moe(
                    hidden_states, topk_output, quant_info, runner_config
                )
                if deferred is not None:
                    return StandardCombineInput(hidden_states=deferred)
            if dispatch_output.hidden_states_scale is not None:
                a_q = hidden_states
                a_sf_t = dispatch_output.hidden_states_scale
                a_sf_t = a_sf_t.reshape(hidden_states.shape[0], -1).contiguous()
            elif (
                isinstance(dispatch_output.hidden_states_pre_quant, tuple)
                and len(dispatch_output.hidden_states_pre_quant) == 2
                and dispatch_output.hidden_states_pre_quant[0].dtype
                == torch.float8_e4m3fn
            ):
                a_q, a_sf_t = dispatch_output.hidden_states_pre_quant
                a_sf_t = a_sf_t.view(torch.uint8).reshape(a_q.shape[0], -1).contiguous()
            else:
                from sglang.srt.layers.quantization.batch_invariant_quant import (
                    use_flashinfer_bi_quantizers,
                )
                from sglang.srt.layers.quantization.fp8_utils import (
                    flashinfer_mxfp8_quantize,
                )

                a_q, a_sf = flashinfer_mxfp8_quantize(
                    hidden_states,
                    False,
                    batch_invariant=use_flashinfer_bi_quantizers(hidden_states.device),
                )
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
            if defer_finalize and use_routed_topk:
                deferred = _try_cuda_fp8_block_decode_moe(
                    hidden_states, topk_output, quant_info, runner_config
                )
                if deferred is not None:
                    return StandardCombineInput(hidden_states=deferred)
            prepared = (
                route_quant_handoff.take(hidden_states)
                if quant_info.weight_block_k == 128
                else None
            )
            if prepared is not None:
                _, a_q, a_sf = prepared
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
                tune_max_num_tokens=next_power_of_2(a_q.shape[0]),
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
                result = None
                if (
                    a_q.shape == (65536, 6144)
                    and materialized_topk
                    and quant_info.use_mxfp8
                    and not torch.compiler.is_compiling()
                ):
                    result = _try_large_mxfp8_prefill(deferred_kwargs)
                if result is None:
                    result = trtllm_fp8_block_scale_routed_moe(**deferred_kwargs)
                output = _make_deferred_finalize_output(result, top_k=routed_top_k)
            else:
                trtllm_fp8_block_scale_routed_moe_out_wrapper(
                    **routed_kwargs,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    output=symm_output,
                    fp8_quantization_type=int(fp8_quantization_type),
                    activation_type=quant_info.activation_type,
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
                tune_max_num_tokens=next_power_of_2(a_q.shape[0]),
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
    # CUDA MXFP4 decode/prefill MoE kernels usable for this layer
    use_cuda_mxfp4_decode_moe: bool = False
    use_cuda_mxfp4_prefill_moe: bool = False


# MXFP8 activations: one UE8M0 scale per 32 elements; byte 127 encodes 1.0.
_MXFP8_BLOCK_SIZE = 32
_UE8M0_ONE = 127
_TRTLLM_FP4_MOE_OP = "flashinfer::trtllm_fp4_block_scale_moe"


# Shared by the runtime SiTU routed call and its prefill autotune:
# the autotuner keys tactics on these arguments, so both must pass the same ones.
def _situ_routed_moe_kwargs(
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo,
) -> dict[str, Any]:
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType

    return dict(
        routing_bias=None,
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
        n_group=None,
        topk_group=None,
        intermediate_size=quant_info.intermediate_size_per_partition,
        local_expert_offset=quant_info.local_expert_offset,
        local_num_experts=quant_info.local_num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.TopK.value,
        activation_type=ActivationType.Situ.value,
    )


def _dummy_situ_routed_inputs(
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo, *, num_tokens: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = quant_info.w13_weight.device
    # Fixed seed: every TP rank must tune on identical routing.
    rng = torch.Generator(device=device).manual_seed(0)
    expert_ids = torch.topk(
        torch.rand(
            num_tokens, quant_info.global_num_experts, generator=rng, device=device
        ),
        top_k,
        dim=1,
    ).indices.to(torch.int32)
    weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.bfloat16, device=device
    )
    # Packed routing: expert id in the high 16 bits, bf16 weight bits in the low 16.
    packed_topk = (expert_ids << 16) | (
        weights.view(torch.int16).to(torch.int32) & 0xFFFF
    )
    hidden_size = quant_info.hidden_size
    hidden_states = torch.zeros(
        num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device
    )
    hidden_states_scale = torch.full(
        (num_tokens, hidden_size // _MXFP8_BLOCK_SIZE),
        _UE8M0_ONE,
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e4m3fn)
    output = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    return packed_topk, hidden_states, hidden_states_scale, output


def situ_routed_moe_autotune_skipped() -> bool:
    from sglang.srt.model_executor.runner.flashinfer_autotune import (
        get_flashinfer_autotune_skip_ops,
    )

    return _TRTLLM_FP4_MOE_OP in get_flashinfer_autotune_skip_ops()


# Call inside an active FlashInfer autotune context. Packed and (ids,
# weights) routing share one tactic key, so a single call covers every routing form.
def tune_situ_routed_moe(
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo, *, num_tokens: int, top_k: int
) -> bool:
    if quant_info.use_cuda_mxfp4_prefill_moe or situ_routed_moe_autotune_skipped():
        return False
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

    packed_topk, hidden_states, hidden_states_scale, output = _dummy_situ_routed_inputs(
        quant_info, num_tokens=num_tokens, top_k=top_k
    )
    trtllm_fp4_block_scale_routed_moe(
        topk_ids=packed_topk,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        top_k=top_k,
        # The runtime call's bucket ceiling, so the tuned buckets are the ones it reads.
        tune_max_num_tokens=next_power_of_2(num_tokens),
        output=output,
        do_finalize=True,
        enable_pdl=trtllm_moe_enable_pdl(num_tokens),
        # Profile every tactic from the workspace the prefill worker reserves for the
        # runtime call instead of per-call scratch; FlashInfer allocates any overflow.
        workspace_buffer=get_resources().buffers.get(_MXFP4_MOE_WORKSPACE),
        **_situ_routed_moe_kwargs(quant_info),
    )
    return True


def _run_cuda_mxfp4_moe(
    x_quant: torch.Tensor,
    x_scale: torch.Tensor,
    packed_topk: Optional[torch.Tensor],
    topk_output,
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    out: Optional[torch.Tensor],
) -> Optional[FlashInferTrtllmDeferredFinalizeOutput]:
    packed = packed_topk is not None
    return run_cuda_mxfp4_moe(
        x_quant,
        x_scale,
        packed_topk if packed else topk_output.topk_ids,
        None if packed else topk_output.topk_weights,
        quant_info.w13_weight,
        quant_info.w13_weight_scale,
        quant_info.w2_weight,
        quant_info.w2_weight_scale,
        activation="situ",
        activation_constants=(
            runner_config.gemm1_alpha,
            runner_config.gemm1_clamp_limit,
        ),
        expert_offset=quant_info.local_expert_offset,
        out=out,
    )


_MXFP4_MOE_WORKSPACE = "trtllm_gen_mxfp4_moe_workspace"


def reserve_trtllm_mxfp4_moe_workspace(
    *, layer: Module, hidden_size: int, intermediate_size: int, precision: str
) -> None:
    if getattr(layer, "use_cuda_mxfp4_prefill_moe", False):
        return
    from flashinfer.fused_moe import trtllm_fused_moe_workspace_size
    from flashinfer.tllm_enums import ActivationType

    # Kernel tests load weights without a published server config.
    if not get_context().is_config_namespace_published("disagg"):
        return
    if get_disagg().disaggregation_mode == "decode":
        return
    # No-combine experts (Ergo) skip FlashInfer's finalize, which is the only
    # step that takes this workspace, so it would only shrink the KV pool.
    if layer.moe_runner_config.no_combine:
        return
    prefill_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    max_num_tokens = next_power_of_2(prefill_tokens * deployment_attn_dp_size())
    # The launcher sizes the first projection by this activation: non-gated
    # ReLU2 (Ergo) has one row block per expert, the gated ones two.
    activation_type = {
        "situ": ActivationType.Situ,
        "relu2": ActivationType.Relu2,
    }.get(layer.moe_runner_config.activation, ActivationType.Swiglu)
    num_bytes = trtllm_fused_moe_workspace_size(
        max_num_tokens=max_num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=layer.num_experts,
        top_k=layer.top_k,
        quant_mode="mxfp4_mxfp8" if precision == "default" else "mxfp4_bf16",
        local_num_experts=layer.num_local_experts,
        activation_type=activation_type.value,
        gemm1_weights=layer.w13_weight,
        gemm1_weights_scale=layer.w13_weight_scale,
        gemm2_weights=layer.w2_weight,
        gemm2_weights_scale=layer.w2_weight_scale,
    )
    buffers = get_resources().buffers
    current = buffers.get(_MXFP4_MOE_WORKSPACE)
    if current is not None and current.numel() >= num_bytes:
        return
    buffers[_MXFP4_MOE_WORKSPACE] = torch.empty(
        num_bytes, dtype=torch.uint8, device=layer.w13_weight.device
    )
    print_info_once(
        f"trtllm-gen MXFP4 MoE workspace reserved: {num_bytes / (1 << 30):.2f} GiB "
        f"for {max_num_tokens} tokens"
    )


def _run_trtllm_mxfp4_relu2(
    x_quant: torch.Tensor,
    x_scale: torch.Tensor,
    topk_output,
    quant_info: FlashInferTrtllmGenMxfp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    hidden_size: int,
) -> StandardCombineInput:
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    routing = _get_routing_for_flashinfer_routed(topk_output)
    top_k = _routing_top_k(routing)
    num_tokens = x_quant.shape[0]
    deferred = runner_config.no_combine
    if num_tokens == 0:
        # FlashInfer infers the scale layout by dividing by the scale's element
        # count, so an empty batch returns empty results without the kernel.
        rows = x_quant.new_empty((0, hidden_size), dtype=torch.bfloat16)
        if not deferred:
            return StandardCombineInput(hidden_states=rows)
        if runner_config.no_combine_rows:
            return StandardCombineInput(
                hidden_states=rows,
                route_index=x_quant.new_empty((0, top_k), dtype=torch.int32),
            )
        return StandardCombineInput(hidden_states=rows.view(0, top_k, hidden_size))
    output = (
        None
        if deferred
        else torch.empty(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=x_quant.device
        )
    )
    result = trtllm_fp4_block_scale_routed_moe(
        topk_ids=routing,
        routing_bias=None,
        hidden_states=x_quant,
        hidden_states_scale=x_scale,
        gemm1_weights=quant_info.w13_weight,
        gemm1_weights_scale=quant_info.w13_weight_scale,
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=quant_info.w2_weight,
        gemm2_weights_scale=quant_info.w2_weight_scale,
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=quant_info.global_num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=quant_info.intermediate_size_per_partition,
        local_expert_offset=quant_info.local_expert_offset,
        local_num_experts=quant_info.local_num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.TopK.value,
        activation_type=ActivationType.Relu2.value,
        tune_max_num_tokens=next_power_of_2(num_tokens),
        output=output,
        do_finalize=not deferred,
        enable_pdl=trtllm_moe_enable_pdl(num_tokens),
        # flashinfer rejects workspace_buffer with do_finalize=False.
        workspace_buffer=(
            None if deferred else get_resources().buffers.get(_MXFP4_MOE_WORKSPACE)
        ),
    )
    if not deferred:
        return StandardCombineInput(hidden_states=output)
    gemm2_out, _, expanded_idx_to_permuted_idx = result[:3]
    rows = gemm2_out.view(-1, gemm2_out.shape[-1])
    if rows.shape[-1] != hidden_size:
        rows = rows[:, :hidden_size].contiguous()
    route_index = expanded_idx_to_permuted_idx.view(-1)[: num_tokens * top_k].view(
        num_tokens, top_k
    )
    if runner_config.no_combine_rows:
        return StandardCombineInput(hidden_states=rows, route_index=route_index)
    gathered = rows[route_index.clamp_min(0).to(torch.int64)]
    gathered.masked_fill_((route_index < 0).unsqueeze(-1), 0)
    return StandardCombineInput(hidden_states=gathered)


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
        assert runner_config.activation in ("situ", "relu2"), (
            "standard topk output only wired for the situ and relu2 paths"
        )
        top_k = topk_output.topk_ids.shape[1]
        router_logits = None
    else:
        # SiTU (Kimi-K3) computes its top-k in FP32 in SGLang (kimi_k3.py forces
        # STANDARD) and passes only the selected experts to this runner.
        assert runner_config.activation != "situ", (
            "SiTU MXFP4 MoE needs precomputed (standard) top-k"
        )
        top_k = topk_output.topk_config.top_k
        router_logits = topk_output.router_logits

    num_tokens = x_quant.shape[0]
    use_cuda_prefill_moe = (
        quant_info.use_cuda_mxfp4_prefill_moe
        and is_standard
        and quant_info.local_expert_offset == 0
        and quant_info.w13_weight.shape[0] == mxfp4_prefill_moe.NUM_EXPERTS
        and num_tokens <= mxfp4_prefill_moe.MAX_TOKENS
    )
    use_cuda_decode_moe = (
        quant_info.use_cuda_mxfp4_decode_moe
        and is_standard
        and num_tokens <= mxfp4_decode_moe.MAX_TOKENS
    )
    if quant_info.use_cuda_mxfp4_prefill_moe and not use_cuda_prefill_moe:
        print_info_once(
            "SGLANG_USE_CUDA_MXFP4_PREFILL_MOE: calls with a non-standard top-k, "
            "sharded experts, or more than 65536 tokens fall back to flashinfer"
        )
    elif quant_info.use_cuda_mxfp4_decode_moe and not use_cuda_decode_moe:
        print_info_once(
            "SGLANG_USE_CUDA_MXFP4_DECODE_MOE: calls with a non-standard top-k or "
            "more than 256 tokens fall back to flashinfer"
        )
    use_cuda_moe = use_cuda_prefill_moe or use_cuda_decode_moe
    if use_cuda_moe and _deferred_finalize_enabled.get():
        return StandardCombineInput(
            hidden_states=_run_cuda_mxfp4_moe(
                x_quant,
                x_scale,
                prepared_packed_topk,
                topk_output,
                quant_info,
                runner_config,
                None,
            )
        )

    if runner_config.activation == "relu2" and not runner_config.is_gated:
        assert is_standard, "relu2 experts take the caller's standard top-k"
        return _run_trtllm_mxfp4_relu2(
            x_quant,
            x_scale,
            topk_output,
            quant_info,
            runner_config,
            origin_hidden_states_dim,
        )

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

    if use_cuda_moe:
        _run_cuda_mxfp4_moe(
            x_quant,
            x_scale,
            prepared_packed_topk,
            topk_output,
            quant_info,
            runner_config,
            symm_output,
        )
        return StandardCombineInput(hidden_states=symm_output)

    if runner_config.activation == "situ":
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        prepared_routing = (
            route_quant_handoff.take_prepared_routing(prepared_packed_topk)
            if is_standard and prepared_packed_topk is not None
            else None
        )
        if prepared_routing is not None:
            metadata, body = prepared_routing
            routed_top_k = prepared_packed_topk.shape[1]
            defer_finalize = _deferred_finalize_enabled.get()
            result = _run_trtllm_prepared_routing_moe(
                quant_info,
                prepared_packed_topk,
                metadata,
                body,
                x_quant,
                x_scale,
                symm_output,
                do_finalize=not defer_finalize,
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
            return StandardCombineInput(hidden_states=symm_output)

        routing = (
            prepared_packed_topk
            if prepared_packed_topk is not None
            else _get_routing_for_flashinfer_routed(topk_output)
        )
        routed_top_k = _routing_top_k(routing)

        defer_finalize = _deferred_finalize_enabled.get()
        result = trtllm_fp4_block_scale_routed_moe(
            topk_ids=routing,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            top_k=routed_top_k,
            tune_max_num_tokens=next_power_of_2(x_quant.shape[0]),
            output=symm_output,
            do_finalize=not defer_finalize,
            enable_pdl=trtllm_moe_enable_pdl(x_quant.shape[0]),
            # flashinfer rejects workspace_buffer with do_finalize=False.
            workspace_buffer=(
                None
                if defer_finalize
                else get_resources().buffers.get(_MXFP4_MOE_WORKSPACE)
            ),
            **_situ_routed_moe_kwargs(quant_info),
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
        tune_max_num_tokens=next_power_of_2(x_quant.shape[0]),
        output=symm_output,
        enable_pdl=trtllm_moe_enable_pdl(x_quant.shape[0]),
        workspace_buffer=get_resources().buffers.get(_MXFP4_MOE_WORKSPACE),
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


class Nvfp4RoutedInputPreQuant(NamedTuple):
    """Pre-quantized NVFP4 routed-MoE activations produced on a side stream."""

    x_q: torch.Tensor
    x_sf: torch.Tensor
    ready: torch.cuda.Event


class Nvfp4PerTokenInputPreQuant(NamedTuple):
    """``quantize_nvfp4_per_token_input`` of the routed input, made ahead of the
    MoE call. ``ready`` is recorded on the producing stream; the consumer waits on
    it before the MoE kernels."""

    x_fp4: torch.Tensor
    x_sf: torch.Tensor
    per_token_scale: torch.Tensor
    ready: Optional[torch.cuda.Event] = None


def quantize_nvfp4_per_token_input(
    hidden_states: torch.Tensor,
) -> Nvfp4PerTokenInputPreQuant:
    """Per-token NVFP4 activation quant of the TRTLLM-Gen routed input:
    ``([T, H/2] uint8, [T, H/16] e4m3 linear scales, per-token fp32 scale)``."""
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
    return Nvfp4PerTokenInputPreQuant(
        hs_fp4_bytes.reshape(seq_len, hidden_size // 2),
        hs_sf_bytes.view(torch.float8_e4m3fn).reshape(seq_len, hidden_size // 16),
        per_token_scale,
    )


def quantize_hidden_states_fp4(
    hidden_states: torch.Tensor,
    input_scale_quant: torch.Tensor,
    *,
    enable_pdl: Optional[bool] = None,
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
        enable_pdl=enable_pdl,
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

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    # Quantize hidden states to FP4
    hidden_states_scale = dispatch_output.hidden_states_scale
    pre_quant = getattr(dispatch_output, "hidden_states_pre_quant", None)
    input_ready: Optional[torch.cuda.Event] = None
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
    if hidden_states_scale is not None:
        # NVFP4 dispatch (flashinfer a2a): inputs are already FP4-quantized by
        # the dispatcher, so pass them through unchanged.
        hs_fp4 = hidden_states
        hs_scale_linear = hidden_states_scale
    elif (
        hidden_pad == 0
        and not quant_info.use_per_token_activation
        and isinstance(pre_quant, Nvfp4RoutedInputPreQuant)
    ):
        hs_fp4, hs_scale_linear, input_ready = pre_quant
    elif quant_info.use_per_token_activation:
        pre_quant = dispatch_output.hidden_states_pre_quant
        if isinstance(pre_quant, Nvfp4PerTokenInputPreQuant):
            assert (
                hidden_pad == 0 and pre_quant.x_fp4.shape[0] == hidden_states.shape[0]
            )
            if pre_quant.ready is not None:
                current_stream = torch.cuda.current_stream()
                current_stream.wait_event(pre_quant.ready)
                for tensor in (
                    pre_quant.x_fp4,
                    pre_quant.x_sf,
                    pre_quant.per_token_scale,
                ):
                    tensor.record_stream(current_stream)
        else:
            pre_quant = quantize_nvfp4_per_token_input(hidden_states)
        hs_fp4, hs_scale_linear = pre_quant.x_fp4, pre_quant.x_sf
        per_token_scale = pre_quant.per_token_scale
    else:
        prepared = (
            route_quant_handoff.take(
                hidden_states, nvfp4_global_scale=quant_info.w13_input_scale_quant
            )
            if hidden_pad == 0
            else None
        )
        if prepared is not None:
            _, hs_fp4, hs_scale_linear = prepared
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
    if not use_routed_topk and TopKOutputChecker.format_is_standard(topk_output):
        use_routed_topk = True

    # Deferred outputs keep the padded width, so padded weights always finalize.
    routewise = runner_config.no_combine_rows
    if routewise and (
        hidden_pad != 0 or not TopKOutputChecker.format_is_standard(topk_output)
    ):
        raise ValueError("Routewise FP4 requires unpadded weights and standard top-k")
    defer_finalize = (_deferred_finalize_enabled.get() or routewise) and hidden_pad == 0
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

    num_tokens = hs_fp4.shape[0]
    hidden_size = (
        hs_fp4.shape[-1] * 2 if hs_fp4.dtype == torch.uint8 else hs_fp4.shape[-1]
    )
    if defer_finalize:
        # Workaround for flashinfer-ai/flashinfer#6077: the ignored buffer's shape
        # keeps the autotune lookup on the tuned entry; drop once fixed upstream.
        symm_output = torch.empty(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=hs_fp4.device
        )
    else:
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

    routing = (
        _get_routing_for_flashinfer_routed(topk_output) if use_routed_topk else None
    )
    # FlashInfer's small-batch finalize sums the top-k outputs in a different order
    # from its large-batch finalize when top_k > 8 (flashinfer-ai/flashinfer#8831;
    # flashinfer-ai/flashinfer#10182 fixed top_k <= 8), so a token's output would
    # depend on its batch size. In deterministic mode, take the unsummed outputs
    # and sum them in one fixed order at every batch size. Only the pre-routed
    # call: its routing weights already carry any routed scaling.
    finalize_in_order = (
        use_routed_topk
        and _routing_top_k(routing) > 8
        and not defer_finalize
        and hidden_pad == 0
        and symm_output.dtype == torch.bfloat16
        # Kernel tests call this runner without a published server config.
        and get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )
    flashinfer_finalize = not (defer_finalize or finalize_in_order)

    if use_routed_topk:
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
            do_finalize=flashinfer_finalize,
            activation_type=activation_type,
            tune_max_num_tokens=next_power_of_2(hs_fp4.shape[0]),
            enable_pdl=trtllm_moe_enable_pdl(hs_fp4.shape[0]),
        )
        moe_kwargs["output"] = symm_output
        if input_ready is not None:
            torch.cuda.current_stream().wait_event(input_ready)
        result = trtllm_fp4_block_scale_routed_moe(**moe_kwargs)
        if defer_finalize:
            result = _make_deferred_finalize_output(
                result,
                top_k=_routing_top_k(routing),
            )
            if routewise:
                ids = topk_output.topk_ids
                route_index = result.expanded_idx_to_permuted_idx.reshape(-1)[
                    : ids.numel()
                ].reshape_as(ids)
                return StandardCombineInput(
                    hidden_states=result.gemm2_out.reshape(-1, hidden_size),
                    route_index=route_index,
                )
        elif finalize_in_order:
            result = _finalize_in_order(
                result, top_k=_routing_top_k(routing), out=symm_output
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
            tune_max_num_tokens=next_power_of_2(hs_fp4.shape[0]),
            enable_pdl=trtllm_moe_enable_pdl(hs_fp4.shape[0]),
        )
        moe_kwargs["output"] = symm_output
        if input_ready is not None:
            torch.cuda.current_stream().wait_event(input_ready)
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
    gemm1_clamp_limit: Optional[torch.Tensor] = None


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
                gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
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
                tune_max_num_tokens=next_power_of_2(hidden_states.shape[0]),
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
                gemm1_clamp_limit=quant_info.gemm1_clamp_limit,
                num_experts=quant_info.global_num_experts,
                top_k=topk_config.top_k,
                n_group=topk_config.num_expert_group,
                topk_group=topk_config.topk_group,
                intermediate_size=runner_config.intermediate_size_per_partition,
                local_expert_offset=quant_info.local_expert_offset,
                local_num_experts=runner_config.num_local_experts,
                routing_method_type=runner_config.routing_method_type,
                routed_scaling_factor=runner_config.routed_scaling_factor,
                tune_max_num_tokens=next_power_of_2(hidden_states.shape[0]),
                activation_type=activation_type,
                do_finalize=not defer_finalize,
            )
            if defer_finalize:
                final_hidden_states = _make_deferred_finalize_output(
                    final_hidden_states, top_k=topk_config.top_k
                )

    return StandardCombineInput(hidden_states=final_hidden_states)


@register_fused_func("none", "flashinfer_trtllm")
@register_fused_func("none", "flashinfer_trtllm_fp8_block_decode")
@register_fused_func("none", "flashinfer_trtllm_mxfp8_decode")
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


@register_fused_func("flashinfer_nvlink_one_sided", "flashinfer_trtllm")
@register_fused_func("flashinfer_nvlink_one_sided", "flashinfer_trtllm_routed")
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
