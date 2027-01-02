"""FlashInfer CUTLASS MoE fused funcs.

This module owns the FlashInfer ``cutlass_fused_moe`` calls used by the
unquantized, ModelOpt FP8, ModelOpt NVFP4, W4AFP8, and CUTLASS MXFP4 MoE paths,
plus the shared ``flashinfer_mxfp4`` dispatcher. Quantization methods prepare
a small quant_info payload and route through ``MoeRunner``.
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

import msgspec
import torch

from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    deployment_attn_dp_size,
    is_allocation_symmetric,
)
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    register_fused_func,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils import is_flashinfer_available
from sglang.srt.utils.device import is_sm120
from sglang.srt.utils.triton_utils import next_power_of_2

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.mscclpp import (
        MSCCLPPRankMajorLatencyCombineInput,
        MSCCLPPRankMajorLatencyDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.moe.topk import TopKOutput


@dataclass
class FlashInferCutlassMoeQuantInfo(MoeQuantInfo):
    """Payload for FlashInfer CUTLASS fused MoE.

    ``quant_type`` selects the input/weight conventions:
      - ``"bf16"``: unquantized weights, BF16/FP16 input, no quant scales.
      - ``"fp8"``: FP8 weights, FP8-quantized input, per-tensor scales.
      - ``"fp4"``: NVFP4 packed weights and optional NVFP4 packed input.
      - ``"w4afp8"``: INT4/group-128 packed weights with static FP8
        activation scales.
    """

    quant_type: Literal["bf16", "fp8", "fp4", "w4afp8"]
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    quant_scales: Optional[list[torch.Tensor]] = None
    output_dtype: Optional[torch.dtype] = None
    # Optional per-expert SwiGLU overrides, fp32 [num_local_experts].
    swiglu_alpha: Optional[torch.Tensor] = None
    swiglu_beta: Optional[torch.Tensor] = None
    swiglu_limit: Optional[torch.Tensor] = None
    apply_routed_scaling_factor: bool = True
    pair_w2_weight: Optional[torch.Tensor] = None


def materialize_swiglu_params_for_cutlass(
    runner_config: MoeRunnerConfig,
    num_local_experts: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Per-expert SwiGLU (alpha, beta, limit) tensors for the CUTLASS kernel.

    Returns all-None unless a clamp limit is configured. ``gemm1_alpha``
    implies the GPT-OSS-style ``+1`` up term, so beta then defaults to 1.0;
    without alpha, alpha/beta stay silu-neutral at 1.0 / 0.0. The kernel
    clamps dequantized values, so the limit is in physical units (no
    g1_alphas conversion, unlike trtllm-gen). SiTU carries its clamp in the
    activation itself.
    """
    if runner_config.activation == "situ":
        return None, None, None
    clamp_limit = runner_config.gemm1_clamp_limit or runner_config.swiglu_limit
    if clamp_limit is None:
        return None, None, None
    alpha = runner_config.gemm1_alpha if runner_config.gemm1_alpha is not None else 1.0
    beta = runner_config.gemm1_beta
    if beta is None:
        beta = 1.0 if runner_config.gemm1_alpha is not None else 0.0
    return (
        torch.full(
            (num_local_experts,), float(alpha), dtype=torch.float32, device=device
        ),
        torch.full(
            (num_local_experts,), float(beta), dtype=torch.float32, device=device
        ),
        torch.full(
            (num_local_experts,),
            float(clamp_limit),
            dtype=torch.float32,
            device=device,
        ),
    )


def materialize_situ_params_for_cutlass(
    runner_config: MoeRunnerConfig,
    num_local_experts: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Per-expert SiTU (beta, linear_beta) tensors for the CUTLASS kernel."""
    if runner_config.activation != "situ":
        return None, None
    beta = runner_config.gemm1_alpha if runner_config.gemm1_alpha is not None else 4.0
    linear_beta = (
        runner_config.gemm1_clamp_limit
        if runner_config.gemm1_clamp_limit is not None
        else 25.0
    )
    return (
        torch.full(
            (num_local_experts,), float(beta), dtype=torch.float32, device=device
        ),
        torch.full(
            (num_local_experts,),
            float(linear_beta),
            dtype=torch.float32,
            device=device,
        ),
    )


@dataclass
class FlashInferCutlassMxfp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload for CUTLASS MXFP4 MoE.

    SM90 consumes either W4A16-interleaved weights/scales or the Humming-style
    W4A8 layouts. SM120 consumes packed MXFP4 weights and block-interleaved
    scales with MXFP8 activations.
    """

    # SM90 weights are interleaved; SM120 weights remain checkpoint-packed.
    w13_weight: torch.Tensor  # [E, 2*N, K/2]
    w2_weight: torch.Tensor  # [E, K, N/2]

    # E8M0 block scales in the layout selected by the quantization method.
    w13_weight_scale: torch.Tensor  # [E, 2*N, K/32]
    w2_weight_scale: torch.Tensor  # [E, K, N/32]

    # A non-None global scale selects the SM120 MXFP8 activation path.
    mxfp4_weight_global_scale: Optional[torch.Tensor] = None

    # A complete non-None triplet selects the SM90 Humming W4A8 path. The
    # residuals are FP32 [num_local_experts] and already include the fixed 2^6
    # compensation required by FlashInfer's epilogue.
    w13_humming_residual_scale: Optional[torch.Tensor] = None
    w2_humming_residual_scale: Optional[torch.Tensor] = None
    humming_fc2_act_scale: Optional[torch.Tensor] = None

    # Per-expert bias. GPT-OSS has both; DSv4 leaves both None.
    w13_bias: Optional[torch.Tensor] = None  # bf16 [E, 2*N]
    w2_bias: Optional[torch.Tensor] = None  # bf16 [E, K]

    # Optional per-expert SwiGLU overrides, fp32 [E].
    swiglu_alpha: Optional[torch.Tensor] = None
    swiglu_beta: Optional[torch.Tensor] = None
    swiglu_limit: Optional[torch.Tensor] = None

    # Optional per-expert SiTU overrides, fp32 [E].
    situ_beta: Optional[torch.Tensor] = None
    situ_linear_beta: Optional[torch.Tensor] = None

    # Bailing clamps after SiLU, which the kernel only implements in its
    # SwigluStep variant.
    use_swiglu_step: bool = False

    # GPT-OSS pads its input hidden dim up to the (pre-padded) loaded weight
    # width and trims the output back. DSv4 leaves this as ``None`` (no pad).
    padded_hidden: Optional[int] = None


class FlashInferCutlassRunnerInput(msgspec.Struct, frozen=True):
    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_output: TopKOutput
    output: Optional[torch.Tensor] = None
    enable_alltoall: bool = False

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_CUTLASS


class FlashInferCutlassRunnerOutput(msgspec.Struct, frozen=True):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_CUTLASS


def _flashinfer_cutlass_fused_moe():
    if not is_flashinfer_available():
        raise RuntimeError(
            "flashinfer_cutlass MoE runner backend requires flashinfer to be installed."
        )
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    return cutlass_fused_moe, ActivationType


@functools.lru_cache(maxsize=1)
def flashinfer_cutlass_supports_situ() -> bool:
    """Whether FlashInfer's ``cutlass_fused_moe`` exposes ``ActivationType.Situ``."""
    try:
        cutlass_fused_moe, ActivationType = _flashinfer_cutlass_fused_moe()
        if not hasattr(ActivationType, "Situ"):
            return False
        parameters = inspect.signature(cutlass_fused_moe).parameters
    except (ImportError, RuntimeError, TypeError, ValueError):
        return False
    return "situ_beta" in parameters and "situ_linear_beta" in parameters


# Matches the default tune_max_num_tokens of FlashInfer's cutlass_fused_moe.
_FLASHINFER_DEFAULT_TUNE_MAX_NUM_TOKENS = 8192


# Tune range: the DP-gathered prefill chunk, capped at FlashInfer's default;
# PD decode servers run no prefill, so they size it per call.
def _cutlass_moe_tune_max_num_tokens(num_tokens: int) -> int:
    if get_disagg().disaggregation_mode == "decode":
        return next_power_of_2(num_tokens)
    prefill_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    return min(
        prefill_tokens * deployment_attn_dp_size(),
        _FLASHINFER_DEFAULT_TUNE_MAX_NUM_TOKENS,
    )


def _activation_type(runner_config: MoeRunnerConfig):
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type

    _, ActivationType = _flashinfer_cutlass_fused_moe()
    activation = ActivationType(
        get_activation_type(
            runner_config.activation,
            is_gated=runner_config.is_gated,
        )
    )
    supported = {
        ActivationType.Swiglu,
        ActivationType.Geglu,
        ActivationType.Relu2,
        ActivationType.Identity,
    }
    assert activation in supported, (
        f"Activation {runner_config.activation!r} "
        f"(is_gated={runner_config.is_gated}) maps to {activation.name}, "
        "which is not supported by flashinfer cutlass moe."
    )
    return activation


def _maybe_apply_routed_scaling_factor(
    output: torch.Tensor,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> torch.Tensor:
    if (
        quant_info.apply_routed_scaling_factor
        and runner_config.routed_scaling_factor is not None
    ):
        output.mul_(runner_config.routed_scaling_factor)
    return output


def _prescale_router_weight_on_input(
    dispatch_output: StandardDispatchOutput | FlashinferDispatchOutput,
    runner_config: MoeRunnerConfig,
) -> StandardDispatchOutput | FlashinferDispatchOutput:
    if not runner_config.apply_router_weight_on_input:
        return dispatch_output

    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights

    if dispatch_output.hidden_states_scale is not None:
        raise NotImplementedError(
            "apply_router_weight_on_input is not supported when activations are "
            "quantized before dispatch (flashinfer_cutlass fp4 all-gather path)."
        )

    assert topk_weights.dim() == 2 and topk_weights.shape[-1] == 1, (
        "apply_router_weight_on_input requires topk=1"
    )

    hidden_states = dispatch_output.hidden_states * topk_weights.to(
        dispatch_output.hidden_states.dtype
    )
    unit_scales = torch.ones_like(topk_weights, dtype=torch.float32)
    return dispatch_output._replace(
        hidden_states=hidden_states,
        topk_output=topk_output._replace(topk_weights=unit_scales),
    )


def _prepare_input(
    dispatch_output,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.dtype, int]:
    x = dispatch_output.hidden_states
    x_sf = dispatch_output.hidden_states_scale

    if quant_info.quant_type == "fp8":
        assert quant_info.quant_scales is not None and len(quant_info.quant_scales) == 4
        x, _ = scaled_fp8_quant(x, quant_info.quant_scales[3])
        x_sf = None
        output_dtype = quant_info.output_dtype or dispatch_output.hidden_states.dtype
        output_col = dispatch_output.hidden_states.shape[1]
    elif quant_info.quant_type == "fp4":
        output_dtype = quant_info.output_dtype or torch.bfloat16
        output_col = x.shape[1]
        if x_sf is not None and runner_config.is_gated:
            output_col *= 2
    else:
        assert quant_info.quant_type == "bf16"
        output_dtype = quant_info.output_dtype or x.dtype
        output_col = x.shape[1]

    return x, x_sf, output_dtype, output_col


def _sm120_mtp_mma_supported() -> bool:
    import os

    # Matches only FlashInfer's default FP4 quantizer with the fused FC2 epilogue.
    return (
        is_sm120()
        and envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
        and not envs.FLASHINFER_NVFP4_4OVER6.get()
        and os.environ.get("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "0") == "0"
        and os.environ.get("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH", "0") == "0"
    )


def _flashinfer_autotune_active() -> bool:
    from flashinfer.autotuner import AutoTuner

    return AutoTuner.get().is_tuning_mode


def _run_flashinfer_cutlass(
    *,
    dispatch_output,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    output: Optional[torch.Tensor] = None,
    enable_alltoall: bool = False,
) -> torch.Tensor:
    flashinfer_cutlass_fused_moe, _ = _flashinfer_cutlass_fused_moe()

    dispatch_output = _prescale_router_weight_on_input(dispatch_output, runner_config)
    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights.to(torch.float32)
    topk_ids = topk_output.topk_ids
    x, x_sf, output_dtype, output_col = _prepare_input(
        dispatch_output, quant_info, runner_config
    )

    if (
        quant_info.quant_type == "fp4"
        and not runner_config.is_gated
        and runner_config.activation == "relu2"
        and runner_config.moe_ep_size == runner_config.moe_tp_size == 1
        and x_sf is None
        and not enable_alltoall
        and is_sm120()
    ):
        from sglang.kernels.ops.gemm.sm120_nvfp4_moe import try_nvfp4_moe

        result = try_nvfp4_moe(
            x,
            quant_info.w13_weight,
            quant_info.w2_weight,
            quant_info.quant_scales,
            topk_ids,
            topk_weights,
            output_dtype=output_dtype,
            out=output,
            pair_w2_weight=quant_info.pair_w2_weight,
            # Preserve FlashInfer target/draft tactic discovery during autotuning.
            use_mtp=_sm120_mtp_mma_supported() and not _flashinfer_autotune_active(),
        )
        if result is not None:
            return _maybe_apply_routed_scaling_factor(result, quant_info, runner_config)
    if quant_info.pair_w2_weight is not None:
        raise RuntimeError("A paired NVFP4 weight reached an unsupported MoE path")

    if output is None:
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            output = torch.empty(
                x.shape[0],
                output_col,
                dtype=output_dtype,
                device=x.device,
            )

    w13_weight = quant_info.w13_weight
    w2_weight = quant_info.w2_weight
    quant_scales = quant_info.quant_scales
    if quant_info.quant_type == "fp4":
        w13_weight = w13_weight.view(torch.long)
        w2_weight = w2_weight.view(torch.long)
        assert quant_scales is not None and len(quant_scales) == 6
        quant_scales = [
            quant_scales[0],
            quant_scales[1].view(torch.int32),
            quant_scales[2],
            quant_scales[3],
            quant_scales[4].view(torch.int32),
            quant_scales[5],
        ]

    output = flashinfer_cutlass_fused_moe(
        output=output,
        input=x,
        token_selected_experts=topk_ids.to(torch.int),
        token_final_scales=topk_weights,
        fc1_expert_weights=w13_weight,
        fc2_expert_weights=w2_weight,
        output_dtype=output_dtype,
        input_sf=x_sf,
        quant_scales=quant_scales,
        swiglu_alpha=quant_info.swiglu_alpha,
        swiglu_beta=quant_info.swiglu_beta,
        swiglu_limit=quant_info.swiglu_limit,
        ep_size=runner_config.moe_ep_size,
        ep_rank=runner_config.moe_ep_rank,
        tp_size=runner_config.moe_tp_size,
        tp_rank=runner_config.moe_tp_rank,
        tune_max_num_tokens=_cutlass_moe_tune_max_num_tokens(x.shape[0]),
        activation_type=_activation_type(runner_config),
        enable_alltoall=enable_alltoall,
        use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
    )[0]

    return _maybe_apply_routed_scaling_factor(output, quant_info, runner_config)


class FlashInferCutlassRunnerCore(MoeRunnerCore):
    def run(
        self,
        runner_input: FlashInferCutlassRunnerInput,
        quant_info: MoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> FlashInferCutlassRunnerOutput:
        del running_state
        if hooks is not None:
            raise NotImplementedError(
                "LoRA hooks are not supported by the FlashInfer CUTLASS MoE runner"
            )
        assert isinstance(quant_info, FlashInferCutlassMoeQuantInfo), (
            f"Unexpected quant_info type for flashinfer_cutlass: {type(quant_info)}"
        )
        assert not self.config.apply_router_weight_on_input, (
            "apply_router_weight_on_input is not supported for FlashInfer CUTLASS"
        )

        output = _run_flashinfer_cutlass(
            dispatch_output=runner_input,
            quant_info=quant_info,
            runner_config=self.config,
            output=runner_input.output,
            enable_alltoall=runner_input.enable_alltoall,
        )
        return FlashInferCutlassRunnerOutput(hidden_states=output)

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_CUTLASS


@register_pre_permute("mscclpp_latency_rank_major", "flashinfer_cutlass")
def pre_permute_mscclpp_latency_rank_major_to_flashinfer_cutlass(
    dispatch_output: MSCCLPPRankMajorLatencyDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> FlashInferCutlassRunnerInput:
    del quant_info, runner_config, running_state
    if dispatch_output.hidden_states.dim() != 2:
        raise ValueError("MSCCL++ rank-major dispatch tokens must be two-dimensional")

    if dispatch_output.enable_direct_send:
        raise NotImplementedError(
            "The standard FlashInfer CUTLASS runner produces locally reduced "
            "2-D output and cannot populate MSCCL++ direct-send route output"
        )

    return FlashInferCutlassRunnerInput(
        hidden_states=dispatch_output.hidden_states,
        hidden_states_scale=dispatch_output.hidden_states_scale,
        topk_output=dispatch_output.topk_output,
        output=dispatch_output.expert_output_buffer,
        enable_alltoall=True,
    )


@register_post_permute("flashinfer_cutlass", "mscclpp_latency_rank_major")
def post_permute_flashinfer_cutlass_to_mscclpp_latency_rank_major(
    runner_output: FlashInferCutlassRunnerOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> MSCCLPPRankMajorLatencyCombineInput:
    del quant_info, runner_config, running_state
    from sglang.srt.layers.moe.token_dispatcher.mscclpp import (
        MSCCLPPRankMajorLatencyCombineInput,
    )

    return MSCCLPPRankMajorLatencyCombineInput(
        hidden_states=runner_output.hidden_states,
    )


def _run_flashinfer_w4afp8(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> torch.Tensor:
    x = dispatch_output.hidden_states
    if quant_info.quant_scales is None or len(quant_info.quant_scales) != 8:
        raise ValueError("FlashInfer W4AFP8 requires exactly eight quant scales.")
    if x.dtype != torch.bfloat16:
        raise ValueError("FlashInfer W4AFP8 requires BF16 hidden states.")
    if x.shape[0] == 0:
        return torch.empty_like(x)

    from sglang.srt.layers.moe.topk import TopKOutputChecker

    topk = dispatch_output.topk_output
    if TopKOutputChecker.format_is_bypassed(topk):
        topk = topk.to_standard()
    fused_moe, _ = _flashinfer_cutlass_fused_moe()
    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        output = torch.empty_like(x)
    fused_moe(
        input=x,
        output=output,
        token_selected_experts=topk.topk_ids.to(torch.int32),
        # cutlass_fused_moe requires fp32 router weights.
        token_final_scales=topk.topk_weights.to(torch.float32),
        fc1_expert_weights=quant_info.w13_weight,
        fc2_expert_weights=quant_info.w2_weight,
        quant_scales=quant_info.quant_scales,
        output_dtype=torch.bfloat16,
        tp_size=runner_config.moe_tp_size,
        tp_rank=runner_config.moe_tp_rank,
        ep_size=runner_config.moe_ep_size,
        ep_rank=runner_config.moe_ep_rank,
        activation_type=_activation_type(runner_config),
        use_w4_group_scaling=True,
        use_packed_weights=True,
        use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
        tune_max_num_tokens=_cutlass_moe_tune_max_num_tokens(x.shape[0]),
    )
    return _maybe_apply_routed_scaling_factor(output, quant_info, runner_config)


@register_fused_func("none", "flashinfer_cutlass")
def fused_experts_none_to_flashinfer_cutlass(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    assert isinstance(quant_info, FlashInferCutlassMoeQuantInfo), (
        f"Unexpected quant_info type for flashinfer_cutlass: {type(quant_info)}"
    )

    if quant_info.quant_type == "w4afp8":
        return StandardCombineInput(
            hidden_states=_run_flashinfer_w4afp8(
                dispatch_output, quant_info, runner_config
            )
        )

    output = _run_flashinfer_cutlass(
        dispatch_output=dispatch_output,
        quant_info=quant_info,
        runner_config=runner_config,
    )
    return StandardCombineInput(hidden_states=output)


@register_fused_func("flashinfer_nvlink_one_sided", "flashinfer_cutlass")
def fused_experts_flashinfer_to_flashinfer_cutlass(
    dispatch_output: FlashinferDispatchOutput | StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> FlashinferCombineInput | StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

    # All-gather prefill must use ordinary expert execution and reduce-scatter
    # combine, without the decode A2A workspace or kernel layout.
    if isinstance(dispatch_output, StandardDispatchOutput):
        return fused_experts_none_to_flashinfer_cutlass(
            dispatch_output, quant_info, runner_config
        )

    assert isinstance(quant_info, FlashInferCutlassMoeQuantInfo), (
        f"Unexpected quant_info type for flashinfer_cutlass: {type(quant_info)}"
    )

    output = _run_flashinfer_cutlass(
        dispatch_output=dispatch_output,
        quant_info=quant_info,
        runner_config=runner_config,
        output=dispatch_output.moe_output,
        enable_alltoall=True,
    )
    return FlashinferCombineInput(hidden_states=output)


@register_fused_func("none", "flashinfer_mxfp4")
def fused_experts_none_to_flashinfer_mxfp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """Dispatch flashinfer_mxfp4 by quant-info type.

    Both mxfp4 paths register under this single ``("none", "flashinfer_mxfp4")``
    key but call different kernels.
    """
    if isinstance(quant_info, FlashInferCutlassMxfp4MoeQuantInfo):
        return _fused_experts_flashinfer_mxfp4_cutlass(
            dispatch_output, quant_info, runner_config
        )

    # Keep one fused-op registration for the shared backend while loading the
    # TRT-LLM implementation only when its quant-info type is dispatched.
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmGenMxfp4MoeQuantInfo,
        _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen,
    )

    if isinstance(quant_info, FlashInferTrtllmGenMxfp4MoeQuantInfo):
        return _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen(
            dispatch_output, quant_info, runner_config
        )
    raise TypeError(
        f"Unexpected quant_info type for flashinfer_mxfp4: {type(quant_info)}"
    )


def _fused_experts_flashinfer_mxfp4_cutlass(
    dispatch_output: StandardDispatchOutput,
    quant_info: FlashInferCutlassMxfp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    x = dispatch_output.hidden_states
    if x.shape[0] == 0:
        return StandardCombineInput(hidden_states=x)

    flashinfer_cutlass_fused_moe, ActivationType = _flashinfer_cutlass_fused_moe()

    topk_output = dispatch_output.topk_output

    # Under ``--moe-runner-backend flashinfer_mxfp4`` topk may be in bypassed
    # form (the SM100 trtllm-gen path does routing internally). The CUTLASS
    # SM90 path needs explicit topk_ids / topk_weights; materialize here.
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights

    # GPT-OSS: pad input hidden dim up to the loaded weight width. DSv4
    # leaves padded_hidden as None (or equal to origin_hidden), no pad.
    origin_hidden = x.shape[-1]
    padded_hidden = quant_info.padded_hidden
    do_pad = padded_hidden is not None and padded_hidden != origin_hidden
    if do_pad:
        x = torch.nn.functional.pad(
            x,
            (0, padded_hidden - origin_hidden),
            mode="constant",
            value=0.0,
        )

    weight_global_scale = quant_info.mxfp4_weight_global_scale
    use_mxfp8_act_scaling = weight_global_scale is not None
    w13_humming_residual_scale = quant_info.w13_humming_residual_scale
    w2_humming_residual_scale = quant_info.w2_humming_residual_scale
    humming_fc2_act_scale = quant_info.humming_fc2_act_scale
    humming_scales = (
        w13_humming_residual_scale,
        w2_humming_residual_scale,
        humming_fc2_act_scale,
    )
    use_wfp4afp8_humming = any(scale is not None for scale in humming_scales)
    if use_wfp4afp8_humming and not all(scale is not None for scale in humming_scales):
        raise ValueError(
            "SM90 Humming MXFP4 MoE requires both expert residual scales "
            "and the FC2 activation scale."
        )
    if use_wfp4afp8_humming and use_mxfp8_act_scaling:
        raise ValueError("SM90 Humming and SM120 MXFP8 scaling are mutually exclusive.")
    input_sf = None
    fc1_expert_weights = quant_info.w13_weight
    fc2_expert_weights = quant_info.w2_weight
    if weight_global_scale is not None:
        from flashinfer import mxfp8_quantize

        from sglang.srt.layers.quantization.batch_invariant_quant import (
            use_flashinfer_bi_quantizers,
        )

        x, input_sf = mxfp8_quantize(
            x,
            is_sf_swizzled_layout=True,
            alignment=32,
            batch_invariant=use_flashinfer_bi_quantizers(x.device),
        )
        fc1_expert_weights = fc1_expert_weights.view(torch.int64)
        fc2_expert_weights = fc2_expert_weights.view(torch.int64)
        quant_scales = [
            quant_info.w13_weight_scale.view(torch.int32),
            weight_global_scale,
            quant_info.w2_weight_scale.view(torch.int32),
            weight_global_scale,
        ]
    elif use_wfp4afp8_humming:
        assert w13_humming_residual_scale is not None
        assert w2_humming_residual_scale is not None
        assert humming_fc2_act_scale is not None
        quant_scales = [
            quant_info.w13_weight_scale.view(torch.int32),
            w13_humming_residual_scale,
            humming_fc2_act_scale,
            quant_info.w2_weight_scale.view(torch.int32),
            w2_humming_residual_scale,
        ]
    else:
        quant_scales = [
            quant_info.w13_weight_scale.view(torch.int32),
            quant_info.w2_weight_scale.view(torch.int32),
        ]

    out_hidden = padded_hidden if do_pad else origin_hidden
    output_dtype = torch.bfloat16
    is_situ = runner_config.activation == "situ"
    if is_situ:
        if not use_mxfp8_act_scaling:
            raise NotImplementedError(
                "FlashInfer CUTLASS MXFP4 SiTU requires SM120 MXFP8 activation scaling."
            )
        if not flashinfer_cutlass_supports_situ():
            raise RuntimeError(
                "FlashInfer CUTLASS MXFP4 SiTU requires FlashInfer with "
                "ActivationType.Situ and situ_beta/situ_linear_beta support."
            )
        activation_type = ActivationType.Situ
        situ_beta = quant_info.situ_beta
        situ_linear_beta = quant_info.situ_linear_beta
        if situ_beta is None or situ_linear_beta is None:
            situ_beta, situ_linear_beta = materialize_situ_params_for_cutlass(
                runner_config,
                quant_info.w13_weight.shape[0],
                x.device,
            )
        situ_kwargs = {
            "situ_beta": situ_beta,
            "situ_linear_beta": situ_linear_beta,
        }
    else:
        activation_type = (
            ActivationType.SwigluStep
            if quant_info.use_swiglu_step
            else ActivationType.Swiglu
        )
        situ_kwargs = {}

    # FlashInfer 0.6.17 intentionally reverted the Humming API. Do not pass the
    # new keyword at all on the existing W4A16/MXFP8 paths, so those paths keep
    # working with SGLang's currently pinned release.
    humming_kwargs = {"use_wfp4afp8_humming": True} if use_wfp4afp8_humming else {}
    from sglang.srt.layers import zero_copy_context

    out = (
        None
        if do_pad
        else zero_copy_context.get_moe_output_spec(
            torch.Size((x.shape[0], out_hidden)),
            output_dtype,
            x.device,
        )
    )
    if out is None:
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            out = torch.empty(
                x.shape[0], out_hidden, dtype=output_dtype, device=x.device
            )

    flashinfer_cutlass_fused_moe(
        input=x,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        fc1_expert_weights=fc1_expert_weights,
        fc2_expert_weights=fc2_expert_weights,
        output_dtype=output_dtype,
        quant_scales=quant_scales,
        input_sf=input_sf,
        fc1_expert_biases=quant_info.w13_bias,
        fc2_expert_biases=quant_info.w2_bias,
        swiglu_alpha=quant_info.swiglu_alpha,
        swiglu_beta=quant_info.swiglu_beta,
        swiglu_limit=quant_info.swiglu_limit,
        tp_size=runner_config.moe_tp_size,
        tp_rank=runner_config.moe_tp_rank,
        ep_size=runner_config.moe_ep_size,
        ep_rank=runner_config.moe_ep_rank,
        use_w4_group_scaling=not use_mxfp8_act_scaling,
        use_mxfp8_act_scaling=use_mxfp8_act_scaling,
        activation_type=activation_type,
        tune_max_num_tokens=_cutlass_moe_tune_max_num_tokens(x.shape[0]),
        output=out,
        use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
        **situ_kwargs,
        **humming_kwargs,
    )

    if do_pad:
        out = out[:, :origin_hidden].contiguous()

    return StandardCombineInput(hidden_states=out)
