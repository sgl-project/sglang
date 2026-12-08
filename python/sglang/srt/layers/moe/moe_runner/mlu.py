# SPDX-License-Identifier: Apache-2.0
"""BF16 expert compute for standard and MLU EP dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch_mlu_ops

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.token_dispatcher.mlu import (
    MLUEPCombineInput,
    MLUEPDispatchOutput,
    _MLUEPGraphCombineInput,
    _MLUEPGraphDispatchOutput,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput


# Shared dataclass constructors cannot be inherited by msgspec.Struct.
@MoeQuantInfo.register
class MLUMoeQuantInfo(msgspec.Struct):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    w13_weight_bias: Optional[torch.Tensor] = None
    w2_weight_bias: Optional[torch.Tensor] = None


@RunnerInput.register
class MLURunnerInput(msgspec.Struct):
    hidden_states: torch.Tensor
    token_counts: Optional[torch.Tensor]
    cumulative_counts: Optional[torch.Tensor]
    max_tokens_per_expert: int
    down_output_buffer: Optional[torch.Tensor] = None
    expand_idx: Optional[torch.Tensor] = None
    start_expert_id: int = 0

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.MLU


@RunnerOutput.register
class MLURunnerOutput(msgspec.Struct):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.MLU


class MLURunnerCore(MoeRunnerCore):
    runner_backend = MoeRunnerBackend.MLU

    @staticmethod
    def validate_config(config: MoeRunnerConfig) -> None:
        if config.params_dtype != torch.bfloat16:
            raise NotImplementedError(
                "MLU MoE currently supports BF16 expert weights only."
            )
        if config.apply_router_weight_on_input:
            raise NotImplementedError(
                "MLU MoE applies router weights during output combination."
            )
        if (
            config.activation != "silu"
            or not config.is_gated
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is not None
            or config.swiglu_limit is not None
        ):
            raise NotImplementedError("MLU MoE currently supports gated SiLU only.")

    def run(
        self,
        runner_input: MLURunnerInput,
        quant_info: MLUMoeQuantInfo,
        running_state: dict,
        hooks=None,
    ) -> MLURunnerOutput:
        if runner_input.hidden_states.shape[0] == 0:
            return MLURunnerOutput(hidden_states=runner_input.hidden_states)
        num_experts = quant_info.w13_weight.shape[0]
        gate_up = torch_mlu_ops.group_gemm(
            a=runner_input.hidden_states,
            b=quant_info.w13_weight,
            group_list=runner_input.token_counts,
            expand_idx=runner_input.expand_idx,
            c=None,
            alpha=None,
            beta=None,
            max_in_group_list=runner_input.max_tokens_per_expert,
            bias=quant_info.w13_weight_bias,
            trans_b=True,
        )
        activated = torch_mlu_ops.moe_active(
            input=gate_up,
            act_mode="silu",
            is_gated=True,
            output=gate_up[:, : gate_up.shape[-1] // 2],
            cusum_token_count=runner_input.cumulative_counts,
            start_expert_id=runner_input.start_expert_id,
            expert_size=num_experts,
        )
        down = torch_mlu_ops.group_gemm(
            a=activated,
            b=quant_info.w2_weight,
            group_list=runner_input.token_counts,
            expand_idx=None,
            c=None,
            alpha=None,
            beta=None,
            max_in_group_list=runner_input.max_tokens_per_expert,
            bias=quant_info.w2_weight_bias,
            d=runner_input.down_output_buffer,
            trans_b=True,
        )
        return MLURunnerOutput(hidden_states=down)


@register_pre_permute("standard", "mlu")
def pre_permute_standard_to_mlu(
    dispatch_output: StandardDispatchOutput,
    quant_info: MLUMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> MLURunnerInput:
    """Pack rows for this rank's experts and retain the routing for combine."""
    x = dispatch_output.hidden_states
    if x.dtype != torch.bfloat16:
        raise NotImplementedError("MLU MoE requires BF16 activations.")
    routing = {
        "topk_weights": dispatch_output.topk_output.topk_weights,
        "input_shape": x.shape,
    }
    running_state["mlu_routing"] = routing
    if x.shape[0] == 0:
        return MLURunnerInput(
            hidden_states=x,
            token_counts=None,
            cumulative_counts=None,
            max_tokens_per_expert=0,
        )
    num_local_experts = quant_info.w13_weight.shape[0]
    start_expert_id = runner_config.moe_ep_rank * num_local_experts

    # Only GEMM needs local counts. Packing, SiLU and combine use the same
    # interval in the full prefix sum, with -1 routes excluded by TMO.
    expand, combine, counts, cumulative = torch_mlu_ops.moe_gen_idx(
        expert_id=dispatch_output.topk_output.topk_ids.to(torch.int32).contiguous(),
        expert_num=runner_config.num_experts,
    )
    packed = torch_mlu_ops.moe_expand_input(
        input=x,
        gather_idx=expand,
        cusum_token_count=cumulative,
        start_expert_id=start_expert_id,
        expert_size=num_local_experts,
    )
    routing["combine_indices"] = combine
    routing["cumulative_counts"] = cumulative
    routing["start_expert_id"] = start_expert_id
    return MLURunnerInput(
        hidden_states=packed,
        token_counts=counts[start_expert_id : start_expert_id + num_local_experts],
        cumulative_counts=cumulative,
        max_tokens_per_expert=x.shape[0],
        # GEMM1 is the last reader of the packed rows. GEMM2 restores their width.
        down_output_buffer=packed,
        start_expert_id=start_expert_id,
    )


@register_post_permute("mlu", "standard")
def post_permute_mlu_to_standard(
    runner_output: MLURunnerOutput,
    quant_info: MLUMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:
    """Restore token order and sum expert outputs using the routing weights."""
    routing = running_state.pop("mlu_routing")
    if routing["input_shape"][0] == 0:
        return StandardCombineInput(hidden_states=runner_output.hidden_states)
    combined = torch_mlu_ops.moe_combine_result(
        input=runner_output.hidden_states,
        reduce_weight=routing["topk_weights"],
        gather_ids=routing["combine_indices"],
        residual=None,
        cusum_token_count=routing["cumulative_counts"],
        start_expert_id=routing["start_expert_id"],
        expert_size=quant_info.w13_weight.shape[0],
    )
    return StandardCombineInput(hidden_states=combined.view(routing["input_shape"]))


@register_pre_permute("deepep_normal", "mlu")
@register_pre_permute("deepep_ll", "mlu")
def pre_permute_ep_to_mlu(
    dispatch_output: MLUEPDispatchOutput,
    quant_info: MLUMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> MLURunnerInput:
    """Pass the received rows and optional All2AllV gather indices to GEMM1."""
    running_state["mlu_ep_forward_state"] = dispatch_output.forward_state
    return MLURunnerInput(
        hidden_states=dispatch_output.hidden_states,
        token_counts=dispatch_output.expert_num_tokens,
        cumulative_counts=dispatch_output.local_cumulative_counts,
        max_tokens_per_expert=dispatch_output.max_tokens_per_expert,
        down_output_buffer=dispatch_output.down_output_buffer,
        expand_idx=dispatch_output.expand_idx,
    )


@register_post_permute("mlu", "deepep_normal")
@register_post_permute("mlu", "deepep_ll")
def post_permute_mlu_to_ep(
    runner_output: MLURunnerOutput,
    quant_info: MLUMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> MLUEPCombineInput:
    """Leave reverse communication and router weighting to dispatcher combine."""
    return MLUEPCombineInput(
        hidden_states=runner_output.hidden_states,
        forward_state=running_state.pop("mlu_ep_forward_state"),
    )


@eager_on_graph
def _eager_mlu_moe_runner(
    runner: MoeRunner,
    quant_info: MLUMoeQuantInfo,
    combine_input: _MLUEPGraphCombineInput,
) -> None:
    """Resolve fresh routing inside the pre-permute/core/post-permute boundary."""
    combine_input.result = runner.run(
        dispatch_output=combine_input.dispatch_output.result, quant_info=quant_info
    )


def run_mlu_moe(
    runner: MoeRunner,
    dispatch_output: DispatchOutput,
    quant_info: MLUMoeQuantInfo,
) -> CombineInput:
    """Defer expert execution until All2AllV dispatch has run on each BCG replay."""
    if not isinstance(dispatch_output, _MLUEPGraphDispatchOutput):
        return runner.run(dispatch_output=dispatch_output, quant_info=quant_info)

    combine_input = _MLUEPGraphCombineInput(dispatch_output=dispatch_output)
    _eager_mlu_moe_runner(
        runner=runner, quant_info=quant_info, combine_input=combine_input
    )
    return combine_input
