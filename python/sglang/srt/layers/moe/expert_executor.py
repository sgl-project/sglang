from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


@dataclass(frozen=True)
class MoeExpertExecutorContext:
    """Model and runtime context for selecting an external expert executor.

    Wired into ``get_moe_impl_class(quant_config, context=...)`` across
    frontier MoE model families so out-of-tree platforms can inspect model
    structure and parallelism before choosing an expert executor class.
    """

    model_family: str
    layer_id: int
    num_experts: int
    num_redundant_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    activation: str
    reduce_results: bool
    quant_config: Optional[QuantizationConfig]
    prefix: str
    tp_size: int
    moe_tp_size: int
    moe_ep_size: int
    with_bias: bool = False
    is_gated: bool = True
    apply_router_weight_on_input: bool = False
    num_fused_shared_experts: int = 0
    routed_scaling_factor: Optional[float] = None
    gate_up_interleaved: bool = True


def build_moe_expert_executor_context(
    *,
    model_family: str,
    layer_id: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    quant_config: Optional[QuantizationConfig] = None,
    prefix: str = "",
    num_redundant_experts: int = 0,
    activation: str = "silu",
    reduce_results: bool = False,
    with_bias: bool = False,
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    gate_up_interleaved: bool = True,
    tp_size: Optional[int] = None,
    moe_tp_size: Optional[int] = None,
    moe_ep_size: Optional[int] = None,
) -> MoeExpertExecutorContext:
    """Build a ``MoeExpertExecutorContext`` with parallelism read from runtime context."""
    if tp_size is None or moe_tp_size is None or moe_ep_size is None:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if tp_size is None:
            tp_size = parallel.tp_size
        if moe_tp_size is None:
            moe_tp_size = parallel.moe_tp_size
        if moe_ep_size is None:
            moe_ep_size = parallel.moe_ep_size

    return MoeExpertExecutorContext(
        model_family=model_family,
        layer_id=layer_id,
        num_experts=num_experts,
        num_redundant_experts=num_redundant_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        activation=activation,
        reduce_results=reduce_results,
        quant_config=quant_config,
        prefix=prefix,
        tp_size=tp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        with_bias=with_bias,
        is_gated=is_gated,
        apply_router_weight_on_input=apply_router_weight_on_input,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=routed_scaling_factor,
        gate_up_interleaved=gate_up_interleaved,
    )
