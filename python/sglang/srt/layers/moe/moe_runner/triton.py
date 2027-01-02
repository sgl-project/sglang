from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_fused_func,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.mscclpp import (
        MSCCLPPExpertMajorLatencyCombineInput,
        MSCCLPPExpertMajorLatencyDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@dataclass
class TritonRunnerInput(RunnerInput):
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON


@dataclass
class TritonRunnerOutput(RunnerOutput):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON


@dataclass
class TritonMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    b13: Optional[torch.Tensor] = None
    b2: Optional[torch.Tensor] = None
    use_mxfp8: bool = False
    use_fp8_w8a8: bool = False
    use_int8_w8a8: bool = False
    use_int8_w8a16: bool = False
    use_int4_w4a16: bool = False
    per_channel_quant: bool = False
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    w13_zp: Optional[torch.Tensor] = None
    w2_zp: Optional[torch.Tensor] = None
    a13_scale: Optional[torch.Tensor] = None
    a2_scale: Optional[torch.Tensor] = None
    block_shape: Optional[List[int]] = None
    # The down projection's scale block when it differs from block_shape: a TP
    # shard that splits checkpoint blocks refines only the split dimension.
    w2_block_shape: Optional[List[int]] = None
    # w13 rows were permuted to interleave gate/up at load, so the activation
    # must be applied by the fused up-GEMM epilogue (see fused_moe_kernel).
    fuse_swiglu_interleaved: bool = False


def _topk_ids_may_be_nonlocal(config: MoeRunnerConfig) -> bool:
    # only expert parallelism can route a token to an expert this rank does not hold
    return config.num_experts is None or config.num_experts != config.num_local_experts


class TritonRunnerCore(MoeRunnerCore):
    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)

    def run(
        self,
        runner_input: TritonRunnerInput,
        quant_info: TritonMoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> TritonRunnerOutput:
        if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():
            from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import (
                fused_experts_mxfp8,
            )

            out = fused_experts_mxfp8(
                runner_input.hidden_states,
                quant_info.w13_weight,
                quant_info.w2_weight,
                runner_input.topk_weights,
                runner_input.topk_ids,
                quant_info.w13_scale,
                quant_info.w2_scale,
                b1=quant_info.b13,
                b2=quant_info.b2,
                activation=self.config.activation,
                is_gated=self.config.is_gated,
                no_combine=self.config.no_combine,
                inplace=self.config.inplace,
                apply_router_weight_on_input=self.config.apply_router_weight_on_input,
                routed_scaling_factor=self.config.routed_scaling_factor,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_limit=self.config.gemm1_clamp_limit,
                swiglu_limit=self.config.swiglu_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
                sanitize_topk_ids=_topk_ids_may_be_nonlocal(self.config),
            )
            return TritonRunnerOutput(hidden_states=out)

        if quant_info.use_mxfp8 and is_cuda():
            raise NotImplementedError(
                "Triton MoE runner does not support NVIDIA MXFP8; use "
                "--moe-runner-backend deep_gemm (or flashinfer_trtllm)."
            )

        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            _fused_moe_kernel_sequence,
        )

        filter_expert = (
            self.config.num_experts is None
            or self.config.num_experts != self.config.num_local_experts
        )

        out = _fused_moe_kernel_sequence(
            runner_input.hidden_states,
            quant_info.w13_weight,
            quant_info.w2_weight,
            runner_input.topk_weights,
            runner_input.topk_ids,
            runner_input.sorted_token_ids,
            runner_input.expert_ids,
            runner_input.num_tokens_post_padded,
            running_state["config"],
            running_state.get("down_config"),
            running_state.get("down_moe_use_tma", False),
            running_state.get("up_moe_use_tma", False),
            b1=quant_info.b13,
            b2=quant_info.b2,
            use_fp8_w8a8=quant_info.use_fp8_w8a8,
            use_int8_w8a8=quant_info.use_int8_w8a8,
            use_int8_w8a16=quant_info.use_int8_w8a16,
            use_int4_w4a16=quant_info.use_int4_w4a16,
            per_channel_quant=quant_info.per_channel_quant,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            w1_zp=quant_info.w13_zp,
            w2_zp=quant_info.w2_zp,
            a1_scale=quant_info.a13_scale,
            a2_scale=quant_info.a2_scale,
            block_shape=quant_info.block_shape,
            activation=self.config.activation,
            is_gated=self.config.is_gated,
            no_combine=self.config.no_combine,
            no_combine_keep_router_weight=self.config.no_combine_keep_router_weight,
            inplace=self.config.inplace,
            apply_router_weight_on_input=self.config.apply_router_weight_on_input,
            routed_scaling_factor=self.config.routed_scaling_factor,
            gemm1_alpha=self.config.gemm1_alpha,
            gemm1_limit=self.config.gemm1_clamp_limit,
            filter_expert=filter_expert,
            hooks=hooks,
            swiglu_limit=self.config.swiglu_limit,
            fuse_swiglu_interleaved=quant_info.fuse_swiglu_interleaved,
            w2_block_shape=quant_info.w2_block_shape,
            paged_expert_info=self.config.paged_expert_info,
        )

        return TritonRunnerOutput(hidden_states=out)

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON


def _try_routed_bf16_sm120(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> Optional[torch.Tensor]:
    from sglang.srt.layers.quantization.unquant import sm120_qwen_request_rows

    hidden_states = dispatch_output.hidden_states
    # One request's rows on SM120 Qwen (0 otherwise), at most the kernel's 16.
    if not (
        is_cuda()
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= min(16, sm120_qwen_request_rows())
        and dispatch_output.hidden_states_pre_quant is None
        and not quant_info.use_mxfp8
        and not quant_info.use_fp8_w8a8
        and not quant_info.use_int8_w8a8
        and not quant_info.use_int8_w8a16
        and not quant_info.use_int4_w4a16
        and quant_info.b13 is None
        and quant_info.b2 is None
        and not quant_info.fuse_swiglu_interleaved
        and runner_config.activation == "silu"
        and runner_config.is_gated
        and not runner_config.no_combine
        and not runner_config.apply_router_weight_on_input
        and runner_config.routed_scaling_factor in (None, 1.0)
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and not _topk_ids_may_be_nonlocal(runner_config)
    ):
        return None

    from sglang.kernels.ops.moe.routed_bf16_sm120 import (
        can_use_routed_bf16_sm120,
        routed_bf16_sm120,
    )
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if is_batch_invariant_mode_enabled() or not TopKOutputChecker.format_is_standard(
        dispatch_output.topk_output
    ):
        return None

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    if not can_use_routed_bf16_sm120(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_weights,
        topk_ids,
    ):
        return None

    return routed_bf16_sm120(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_weights,
        topk_ids,
        inplace=runner_config.inplace,
    )


def _try_small_batch_bf16_moe(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> Optional[torch.Tensor]:
    from sglang.kernels.ops.moe.small_batch_bf16_moe import (
        SMALL_BATCH_BF16_MOE_MAX_TOKENS,
        can_use_small_batch_bf16_moe,
        small_batch_bf16_moe,
    )

    hidden_states = dispatch_output.hidden_states
    if not (
        is_cuda()
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= SMALL_BATCH_BF16_MOE_MAX_TOKENS
        and dispatch_output.hidden_states_pre_quant is None
        and not quant_info.use_mxfp8
        and not quant_info.use_fp8_w8a8
        and not quant_info.use_int8_w8a8
        and not quant_info.use_int8_w8a16
        and not quant_info.use_int4_w4a16
        and quant_info.b13 is None
        and quant_info.b2 is None
        and not quant_info.fuse_swiglu_interleaved
        and runner_config.activation == "silu"
        and runner_config.is_gated
        and not runner_config.no_combine
        and not runner_config.apply_router_weight_on_input
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and runner_config.paged_expert_info is None
    ):
        return None

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.runtime_context import get_context, get_exec

    if is_batch_invariant_mode_enabled() or not TopKOutputChecker.format_is_standard(
        dispatch_output.topk_output
    ):
        return None

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    if not can_use_small_batch_bf16_moe(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_weights,
        topk_ids,
    ):
        return None

    if get_context().is_config_namespace_published("exec"):
        config = get_exec()
        if config.deterministic.enable_deterministic_inference or (
            config.moe.enable_fused_moe_sum_all_reduce and topk_ids.shape[1] > 2
        ):
            return None

    out = None
    if not runner_config.inplace:
        from sglang.srt.layers.dp_attention import is_allocation_symmetric

        if is_allocation_symmetric():
            from sglang.srt.distributed.device_communicators.pynccl_allocator import (
                use_symmetric_memory,
            )
            from sglang.srt.runtime_context import get_parallel

            with use_symmetric_memory(get_parallel().tp_group):
                out = torch.empty_like(hidden_states)

    return small_batch_bf16_moe(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_weights,
        topk_ids,
        inplace=runner_config.inplace,
        routed_scaling_factor=runner_config.routed_scaling_factor,
        out=out,
    )


@register_fused_func("none", "triton")
def fused_experts_none_to_triton(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    sm120_output = _try_routed_bf16_sm120(dispatch_output, quant_info, runner_config)
    if sm120_output is not None:
        return StandardCombineInput(hidden_states=sm120_output)

    # Keep eager prefill on the regular runner, including short prompts.
    if get_is_capture_mode() and not is_in_prefill_graph_scope():
        small_batch_output = _try_small_batch_bf16_moe(
            dispatch_output, quant_info, runner_config
        )
        if small_batch_output is not None:
            return StandardCombineInput(hidden_states=small_batch_output)

    if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():
        from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import (
            fused_experts_mxfp8,
        )

        topk_weights, topk_ids, _ = dispatch_output.topk_output
        output = fused_experts_mxfp8(
            hidden_states=dispatch_output.hidden_states,
            w1=quant_info.w13_weight,
            w2=quant_info.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            b1=quant_info.b13,
            b2=quant_info.b2,
            activation=runner_config.activation,
            is_gated=runner_config.is_gated,
            no_combine=runner_config.no_combine,
            inplace=runner_config.inplace,
            apply_router_weight_on_input=runner_config.apply_router_weight_on_input,
            routed_scaling_factor=runner_config.routed_scaling_factor,
            gemm1_alpha=runner_config.gemm1_alpha,
            gemm1_limit=runner_config.gemm1_clamp_limit,
            swiglu_limit=runner_config.swiglu_limit,
            gate_up_interleaved=runner_config.gate_up_interleaved,
            sanitize_topk_ids=_topk_ids_may_be_nonlocal(runner_config),
        )
    else:
        if quant_info.use_mxfp8 and is_cuda():
            raise NotImplementedError(
                "Triton MoE runner does not support NVIDIA MXFP8; use "
                "--moe-runner-backend deep_gemm (or flashinfer_trtllm)."
            )
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts,
        )

        # SGLANG_OPT_MOE_QUANT_ONCE: use the caller's pre-quantized activation
        # (per-token-group-128 fp8 q + scales) instead of re-quantizing inside
        # invoke_fused_moe_kernel.
        pre_quant = dispatch_output.hidden_states_pre_quant
        if pre_quant is not None:
            a1_q, a1_scale = pre_quant
        else:
            a1_q, a1_scale = None, quant_info.a13_scale

        output = fused_experts(
            hidden_states=dispatch_output.hidden_states,
            w1=quant_info.w13_weight,
            w2=quant_info.w2_weight,
            topk_output=dispatch_output.topk_output,
            moe_runner_config=runner_config,
            b1=quant_info.b13,
            b2=quant_info.b2,
            use_fp8_w8a8=quant_info.use_fp8_w8a8,
            use_int8_w8a8=quant_info.use_int8_w8a8,
            use_int8_w8a16=quant_info.use_int8_w8a16,
            use_int4_w4a16=quant_info.use_int4_w4a16,
            per_channel_quant=quant_info.per_channel_quant,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            w1_zp=quant_info.w13_zp,
            w2_zp=quant_info.w2_zp,
            a1_scale=a1_scale,
            a2_scale=quant_info.a2_scale,
            block_shape=quant_info.block_shape,
            a1_q=a1_q,
            fuse_swiglu_interleaved=quant_info.fuse_swiglu_interleaved,
            w2_block_shape=quant_info.w2_block_shape,
            paged_expert_info=runner_config.paged_expert_info,
        )

    return StandardCombineInput(
        hidden_states=output,
    )


@register_pre_permute("standard", "triton")
def pre_permute_standard_to_triton(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> TritonRunnerInput:

    # Registered fallback for format-conversion tests and examples.

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _prepare_fused_moe_run,
    )
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    hidden_states, topk_output = (
        dispatch_output.hidden_states,
        dispatch_output.topk_output,
    )

    assert TopKOutputChecker.format_is_standard(topk_output)

    (
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    ) = _prepare_fused_moe_run(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_output.topk_ids,
        use_fp8_w8a8=quant_info.use_fp8_w8a8,
        use_int8_w8a8=quant_info.use_int8_w8a8,
        use_int8_w8a16=quant_info.use_int8_w8a16,
        use_int4_w4a16=quant_info.use_int4_w4a16,
        per_channel_quant=quant_info.per_channel_quant,
        block_shape=quant_info.block_shape,
        w2_block_shape=quant_info.w2_block_shape,
        has_zp=quant_info.w13_zp is not None or quant_info.w2_zp is not None,
        paged_expert_info=runner_config.paged_expert_info,
    )

    running_state["config"] = config
    running_state["down_config"] = down_config
    running_state["down_moe_use_tma"] = down_moe_use_tma
    running_state["up_moe_use_tma"] = up_moe_use_tma

    return TritonRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_output.topk_weights,
        topk_ids=topk_output.topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
    )


@register_post_permute("triton", "standard")
def post_permute_triton_to_standard(
    runner_output: TritonRunnerOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:

    # Registered fallback for format-conversion tests and examples.

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    return StandardCombineInput(
        hidden_states=runner_output.hidden_states,
    )


@register_pre_permute("mscclpp_latency_expert_major", "triton")
def pre_permute_mscclpp_latency_expert_major_to_triton(
    dispatch_output: MSCCLPPExpertMajorLatencyDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> TritonRunnerInput:
    """Use unit routing weights in GEMM; MSCCL++ combine applies the real weights."""
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _prepare_fused_moe_run,
    )

    hidden_states = dispatch_output.hidden_states
    hidden_states_scale = dispatch_output.hidden_states_scale
    masked_m = dispatch_output.masked_m

    if hidden_states_scale is not None:
        raise NotImplementedError(
            "MSCCL++ latency fp8 dispatch (pre-quantized activations) is not yet "
            "supported by the Triton runner; use BF16 latency dispatch."
        )

    num_local_experts, slots_per_expert, hidden_dim = hidden_states.shape
    device = hidden_states.device

    hidden_flat = hidden_states.reshape(
        num_local_experts * slots_per_expert, hidden_dim
    )

    # Each dispatched slot already belongs to one expert.
    # Alignment and activation kernels require int32 expert IDs.
    slot_arange = torch.arange(slots_per_expert, device=device).unsqueeze(0)
    valid = slot_arange < masked_m.to(torch.long).unsqueeze(1)
    expert_col = torch.arange(
        num_local_experts, device=device, dtype=torch.int32
    ).unsqueeze(1)
    # Build padding IDs on-device to avoid host copies during CUDA graph capture.
    pad_id = expert_col.new_full((), -1)
    triton_topk_ids = torch.where(valid, expert_col, pad_id).reshape(-1, 1)
    triton_topk_weights = torch.ones(
        (num_local_experts * slots_per_expert, 1),
        dtype=torch.float32,
        device=device,
    )

    (
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    ) = _prepare_fused_moe_run(
        hidden_flat,
        quant_info.w13_weight,
        quant_info.w2_weight,
        triton_topk_ids,
        use_fp8_w8a8=quant_info.use_fp8_w8a8,
        use_int8_w8a8=quant_info.use_int8_w8a8,
        use_int8_w8a16=quant_info.use_int8_w8a16,
        use_int4_w4a16=quant_info.use_int4_w4a16,
        per_channel_quant=quant_info.per_channel_quant,
        block_shape=quant_info.block_shape,
    )

    running_state["config"] = config
    running_state["down_config"] = down_config
    running_state["down_moe_use_tma"] = down_moe_use_tma
    running_state["up_moe_use_tma"] = up_moe_use_tma
    running_state["mscclpp_latency_shape"] = (
        num_local_experts,
        slots_per_expert,
        hidden_dim,
    )

    return TritonRunnerInput(
        hidden_states=hidden_flat,
        topk_weights=triton_topk_weights,
        topk_ids=triton_topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
    )


@register_post_permute("triton", "mscclpp_latency_expert_major")
def post_permute_triton_to_mscclpp_latency_expert_major(
    runner_output: TritonRunnerOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> MSCCLPPExpertMajorLatencyCombineInput:
    """Leave routing weights to MSCCL++ combine; routed scaling is already applied."""
    from sglang.srt.layers.moe.token_dispatcher.mscclpp import (
        MSCCLPPExpertMajorLatencyCombineInput,
    )

    num_local_experts, slots_per_expert, hidden_dim = running_state[
        "mscclpp_latency_shape"
    ]
    masked_output = runner_output.hidden_states.reshape(
        num_local_experts, slots_per_expert, hidden_dim
    )

    return MSCCLPPExpertMajorLatencyCombineInput(
        hidden_states=masked_output,
    )
