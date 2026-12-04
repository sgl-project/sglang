"""SGLang-owned glue for EvenMoE, the framework-neutral MoE load balancer.

EvenMoE (https://github.com/ai-dynamo/evenmoe, import name ``evenmoe``) owns
the algorithms (L1 expert placement: EPLB variants, UltraEP; L2 replica
routing: static, LPLB, Waterfill, UltraEP). SGLang stays the authority over
the committed expert placement and the collectives; this module translates
between the two. Everything here is a no-op unless
``--moe-load-balancer-algorithm`` is set, and ``evenmoe`` is only imported then.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.eplb.moe_routing_ledger import mark_routed
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec

_FORWARD_MODE_TO_STAGE = {
    ForwardMode.EXTEND: "prefill",
    ForwardMode.DLLM_EXTEND: "prefill",
    ForwardMode.DECODE: "decode",
    ForwardMode.MIXED: "mixed",
    ForwardMode.IDLE: "idle",
    ForwardMode.TARGET_VERIFY: "speculative",
    ForwardMode.DRAFT_EXTEND_V2: "speculative",
}


def route_topk_with_mlb(
    *,
    moe_load_balancer,
    layer_id: int,
    topk_output,
    num_tokens: int,
    num_token_non_padded: Optional[torch.Tensor],
    routed_scaling_factor: float,
):
    """Run the configured L2 pipeline and materialize SGLang TopK output.

    ``topk_output`` holds logical expert ids straight from the router; the
    returned output holds physical ids (and the fused shared-expert slot when
    the pipeline routes it) and has been recorded for EPLB statistics. Routed-
    experts capture keeps the logical ids and runs in TopK before this call.
    """

    from evenmoe.adapters.sglang import (
        to_routing_request,
        to_sglang_routing_output,
    )

    from sglang.srt.layers.moe.topk import StandardTopKOutput

    context = get_context()
    refresh = context.resources.mlb_placement_refresh
    if refresh is not None:
        # Per-layer refresh re-plans this layer from the current batch and
        # commits it before routing reads the placement.
        refresh(layer_id, topk_output.topk_ids)
    request = to_routing_request(
        context=context,
        layer_id=layer_id,
        logical_topk_ids=topk_output.topk_ids,
        topk_weights=topk_output.topk_weights,
        token_count=(
            num_token_non_padded if num_token_non_padded is not None else num_tokens
        ),
        stage=_current_stage(),
        routed_scaling_factor=routed_scaling_factor,
    )
    decision = moe_load_balancer.route_tokens(request)
    output = to_sglang_routing_output(
        decision,
        context=context,
        router_logits=topk_output.router_logits,
        routed_scaling_factor=routed_scaling_factor,
    )
    # With a balancer, physical ids are recorded here rather than in TopK.
    context.resources.expert_distribution_recorder.on_select_experts(
        topk_ids=output.recorded_physical_topk_ids
    )
    # The layer's EP dispatch consumes this (moe_routing_ledger).
    mark_routed(layer_id)
    return StandardTopKOutput(
        topk_weights=output.topk_weights,
        topk_ids=output.topk_ids,
        router_logits=output.router_logits,
    )


def _current_stage() -> Optional[str]:
    """Routing stage of the active forward (ForwardContext.forward_mode)."""
    if not has_forward_context():
        return None
    return _FORWARD_MODE_TO_STAGE.get(get_forward_context().forward_mode)


def get_configured_moe_load_balancer_pipeline():
    """The server's ``--moe-load-balancer-algorithm`` pipeline, or None."""
    return get_moe_load_balancer_pipeline(get_exec().moe.moe_load_balancer_algorithm)


def resolve_moe_load_balancer():
    """The MoELoadBalancer a target (Hash)TopK under construction routes through.

    None for a draft, and unless the pipeline routes after TopK. ModelRunner publishes the
    target's balancer before it builds the model, so it is bound once here
    instead of being attached to every router after loading.
    """
    from sglang.srt.layers.moe.utils import is_draft_moe_model

    # A speculative draft keeps the native routing path.
    if is_draft_moe_model():
        return None
    pipeline = get_configured_moe_load_balancer_pipeline()
    if pipeline is None or not pipeline.capabilities.requires_post_topk_routing:
        return None
    moe_load_balancer = get_context().resources.moe_load_balancer
    if moe_load_balancer is None:
        raise RuntimeError(
            "--moe-load-balancer-algorithm routes after TopK, but no "
            "MoELoadBalancer is published; ModelRunner must create it before "
            "building the model."
        )
    return moe_load_balancer


def get_moe_load_balancer_pipeline(algorithm):
    """Parse ``--moe-load-balancer-algorithm`` into an EvenMoE RoutingPipeline."""
    if algorithm is None:
        return None
    try:
        from evenmoe import RoutingPipeline
    except ImportError as error:
        raise ImportError(
            "--moe-load-balancer-algorithm requires the evenmoe package "
            "(https://github.com/ai-dynamo/evenmoe)."
        ) from error

    pipeline = RoutingPipeline.from_value(algorithm)
    if not pipeline.steps:
        # A set flag must name a policy; leaving it unset is the off state.
        raise ValueError(
            f"--moe-load-balancer-algorithm {algorithm!r} names no routing "
            "policy; omit the flag to disable EvenMoE routing."
        )
    return pipeline


def uses_coupled_placement(pipeline_or_balancer) -> bool:
    """Whether routing is coupled to its own placement policy (today: UltraEP).

    Routing consumes state that placement produces (a per-source-rank quota), so
    the two run as a pair, and the layout keeps each rank's master experts
    fixed. Accepts a RoutingPipeline or the MoELoadBalancer built from it; a
    balancer is asked about its routing pipeline, since its own default
    placement policy is set from --eplb-algorithm for every pipeline.
    """
    pipeline = getattr(pipeline_or_balancer, "routing_pipeline", pipeline_or_balancer)
    return pipeline is not None and pipeline.placement_policy is not None


def refreshes_placement_per_layer(pipeline_or_balancer) -> bool:
    """Whether ``--enable-eplb`` re-plans placement one layer at a time inside
    the forward (``eplb.layer_refresh``) instead of the periodic whole-model
    rebalance (``EPLBManager``).

    A different question from coupling, though today the same pipelines answer
    yes: only UltraEP refreshes per layer, and EvenMoE does not declare it apart.
    """
    return uses_coupled_placement(pipeline_or_balancer)


def resolve_pipeline_a2a_backend(pipeline, moe_a2a_backend: str) -> str:
    """The ``--moe-a2a-backend`` to run ``pipeline`` with: the requested one if
    supported, else the pipeline's first supported backend SGLang has."""
    from evenmoe.adapters.sglang import resolve_sglang_a2a_backend

    return resolve_sglang_a2a_backend(pipeline.capabilities, moe_a2a_backend)
