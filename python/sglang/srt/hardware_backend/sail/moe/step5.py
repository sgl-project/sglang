"""Step5 local MXFP4 experts with post-SiLU clamping on SAIL."""

import torch

from sglang.srt.hardware_backend.sail.moe import mega_moe
from sglang.srt.hardware_backend.sail.moe.step5_config import step5_token_capacity
from sglang.srt.hardware_backend.sail.quantization.mxfp4_mega_moe import (
    SailMxfp4MegaMoEMethod,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.runtime_context import get_parallel

MXFP4_SCALES = (
    ("w13_weight_scale", "gate_proj.weight_scale", "w1"),
    ("w13_weight_scale", "up_proj.weight_scale", "w3"),
    ("w2_weight_scale", "down_proj.weight_scale", "w2"),
)


def select_experts(quant_config, prefix: str):
    if (
        not isinstance(quant_config, Mxfp4Config)
        or not quant_config.is_checkpoint_mxfp4_serialized
    ):
        raise ValueError("Step5 MegaMoE requires a serialized MXFP4 checkpoint")
    ignored = quant_config.ignored_layers or []
    keep_bf16 = is_layer_skipped(add_prefix("experts.w13_weight", prefix), ignored)
    if keep_bf16 != is_layer_skipped(add_prefix("experts.w2_weight", prefix), ignored):
        raise ValueError(
            f"Step5 expert matrices must have matching precision: {prefix}"
        )
    return (FusedMoE if keep_bf16 else SailStep5Experts), keep_bf16


class SailStep5Experts(FusedMoE):
    """Each rank contributes a TP partial alongside Step5's shared BF16 MLP."""

    # forward_impl invokes the packed kernel directly for every batch.
    _sail_mega_moe_only = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if (
            not isinstance(self.quant_method, SailMxfp4MegaMoEMethod)
            or self._mega_moe_mma_type != "mxf4xmxf4"
        ):
            raise ValueError("Step5 MXFP4 post-SiLU MegaMoE requires W4A4")
        if self.moe_tp_size != 1 or self.num_fused_shared_experts:
            raise ValueError("Step5 MegaMoE requires EP=TP and separate shared experts")
        config = self.moe_runner_config
        if (
            config.activation != "silu"
            or not config.is_gated
            or config.gate_up_interleaved
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is None
            or config.swiglu_limit is not None
            or config.apply_router_weight_on_input
            or config.no_combine
            or self.with_bias
        ):
            raise ValueError(
                "Step5 MegaMoE requires split, unbiased gate/up weights, a "
                "post-SiLU limit and routing weights on expert outputs"
            )
        # MXFP4 allocates zero biases even for bias-free layers. Step5 has no
        # checkpoint entries for them and its packed kernel does not read them.
        self.w13_weight_bias = self.w2_weight_bias = None

    def allocate_mega_moe_buffer(self):
        mega_moe.require_packed_experts(self)
        return mega_moe._get_mega_moe_symm_buffer(
            get_parallel().moe_tp_group.device_group,
            num_experts=self._num_local_routed,
            num_max_tokens_per_rank=step5_token_capacity(),
            num_topk=self.top_k,
            hidden=self.hidden_size,
            intermediate_hidden=self.intermediate_size_per_partition,
            mma_type=self._mega_moe_mma_type,
            activation="swiglu_step",
        )

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        topk_output: StandardTopKOutput,
        pre_quant_input=None,
    ) -> torch.Tensor:
        if pre_quant_input is not None:
            raise ValueError("Step5 MegaMoE quantizes BF16 inputs during dispatch")
        if not hidden_states.shape[0]:
            return hidden_states
        buf = self.allocate_mega_moe_buffer()
        cap = step5_token_capacity()
        offset = self._expert_storage_rank * self._num_local_routed
        outputs = []
        for start in range(0, hidden_states.shape[0], cap):
            rows = slice(start, start + cap)
            tokens = hidden_states[rows]
            ids = topk_output.topk_ids[rows].to(torch.int64) - offset
            ids = ids.masked_fill((ids < 0) | (ids >= self._num_local_routed), -1)
            outputs.append(
                mega_moe.run_mega_routed_experts(
                    self,
                    tokens,
                    ids,
                    topk_output.topk_weights[rows],
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size_per_partition,
                    top_k=self.top_k,
                    num_tokens=tokens.shape[0],
                    activation="swiglu_step",
                    activation_clamp=self.moe_runner_config.gemm1_clamp_limit,
                    buf=buf,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
