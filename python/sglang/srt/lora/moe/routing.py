"""Build the route views required by a MoE LoRA plan."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.kernels.ops.lora.common.route_view import RouteView, RouteViewKind
from sglang.kernels.ops.lora.common.routing import build_route
from sglang.srt.lora.moe.plan import (
    MoePlan,
    RouteBuilderFamily,
    RouteRequirement,
)
from sglang.srt.lora.workspace import LoraWorkspace


@dataclass(slots=True)
class MoeLoraRoutes:
    raw_per_expert: RouteView | None = None
    raw_shared_outer: RouteView | None = None
    aligned_per_expert: RouteView | None = None
    aligned_shared_outer: RouteView | None = None
    shared_token: RouteView | None = None

    def raw(self, is_shared_outer: bool) -> RouteView:
        if is_shared_outer:
            return self._require(self.raw_shared_outer, "raw_shared_outer")
        return self._require(self.raw_per_expert, "raw_per_expert")

    def aligned(self, is_shared_outer: bool) -> RouteView:
        if is_shared_outer:
            return self._require(self.aligned_shared_outer, "aligned_shared_outer")
        return self._require(self.aligned_per_expert, "aligned_per_expert")

    @staticmethod
    def _require(route: RouteView | None, field: str) -> RouteView:
        if route is None:
            raise ValueError(f"the execution plan did not request {field}")
        return route


def build_moe_routes(
    plan: MoePlan,
    *,
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_local_experts: int,
    max_loras: int,
    block_size: int,
    workspace: LoraWorkspace,
    requirements: frozenset[RouteRequirement] | None = None,
    out: MoeLoraRoutes | None = None,
    filter_remote: bool = False,
) -> MoeLoraRoutes:
    requirements = plan.route_requirements() if requirements is None else requirements
    if out is None:
        out = MoeLoraRoutes()
    if RouteRequirement.RAW_PER_EXPERT in requirements:
        out.raw_per_expert = build_route(
            token_lora_mapping,
            group_ids=topk_ids,
            groups_per_slot=num_local_experts,
            max_loras=max_loras,
            block_size=block_size,
            view=RouteViewKind.RAW,
        )
    if RouteRequirement.RAW_SHARED_OUTER in requirements:
        out.raw_shared_outer = build_route(
            token_lora_mapping,
            group_ids=topk_ids,
            groups_per_slot=1,
            max_loras=max_loras,
            block_size=block_size,
            view=RouteViewKind.RAW,
        )

    # Remote EP pairs have no local provider row; omit them from aligned routes
    # whenever act_pairs is not materialized (no pair-major row needs zeroing).
    valid_groups = (
        num_local_experts if filter_remote and plan.down_a_uses_provider_rows else None
    )

    def _build_per_expert() -> RouteView:
        return build_route(
            token_lora_mapping,
            group_ids=topk_ids,
            groups_per_slot=num_local_experts,
            max_loras=max_loras,
            block_size=block_size,
            view=RouteViewKind.ALIGNED,
            workspace=workspace,
            tensor_prefix="route:aligned_per_expert",
            valid_groups=valid_groups,
        )

    def _build_shared() -> None:
        out.aligned_shared_outer = build_route(
            token_lora_mapping,
            group_ids=topk_ids,
            groups_per_slot=1,
            max_loras=max_loras,
            block_size=block_size,
            view=RouteViewKind.ALIGNED,
            workspace=workspace,
            tensor_prefix="route:aligned_shared_outer",
            valid_groups=valid_groups,
        )

    if (
        plan.route_builder
        in (RouteBuilderFamily.PARALLEL_SHARED_OUTER, RouteBuilderFamily.BESIDE_BASE)
        and RouteRequirement.ALIGNED_PER_EXPERT in requirements
        and RouteRequirement.ALIGNED_SHARED_OUTER in requirements
    ):
        out.aligned_per_expert = workspace.run_parallel(
            name="route:parallel",
            device=topk_ids.device,
            compute=_build_per_expert,
            side=_build_shared,
        )
    else:
        if RouteRequirement.ALIGNED_PER_EXPERT in requirements:
            out.aligned_per_expert = _build_per_expert()
        if RouteRequirement.ALIGNED_SHARED_OUTER in requirements:
            _build_shared()

    if RouteRequirement.SHARED_TOKEN_PLAN in requirements:

        def build_token_route():
            # Shared experts use one row per token, grouped by adapter slot.
            return build_route(
                token_lora_mapping,
                max_loras=max_loras,
                block_size=block_size,
                view=RouteViewKind.ALIGNED,
                workspace=workspace,
                tensor_prefix=f"route:shared_token:sorted:{block_size}",
            )

        out.shared_token = workspace.route(
            token_lora_mapping, ("sorted", block_size, max_loras), build_token_route
        )
    return out
