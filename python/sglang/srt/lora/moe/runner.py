"""Execute a bound MoE LoRA plan; base-only tokens use adapter slot -1."""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import msgspec
import torch
import triton

from sglang.kernels.ops.lora.common.lora_a import (
    grouped_lora_a,
    per_row_lora_a,
    shrink_column_tiles,
)
from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.kernels.ops.lora.moe.lora_b import (
    invoke_down_b_into_base,
    run_lora_b,
    used_slot_list,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.base_gemm_provider.base import (
    MoeBaseProvider,
)
from sglang.srt.lora.moe.families import family_of_layer, resolve_vendor
from sglang.srt.lora.moe.plan import (
    ActFamily,
    AFamily,
    ASpec,
    BFamily,
    BridgeLayout,
    BSpec,
    DownOverlap,
    FinalizeFamily,
    GateUpOverlap,
    MoeLoraLaunchConfig,
    MoePlan,
    PlanSchedule,
    RouteBuilderFamily,
    RouteRequirement,
    SelectedPlan,
    Site,
    resolve_plans,
)
from sglang.srt.lora.moe.quant_info import nvfp4_activation_scale_mode
from sglang.srt.lora.moe.routing import MoeLoraRoutes, build_moe_routes
from sglang.srt.lora.utils import Phase, architecture_for_capability
from sglang.srt.lora.workspace import (
    LoraWorkspace,
    MoeStageGroup,
    MoeStageLayout,
    MoeStageSpec,
    plan_moe_stage_layout,
)

logger = logging.getLogger(__name__)

_BASE_ONLY_ROWS = {Phase.PREFILL: "route_major", Phase.DECODE: "expert_major"}


@functools.cache
def _beside_base_routes(
    plan: MoePlan,
) -> tuple[frozenset[RouteRequirement], frozenset[RouteRequirement]]:
    """Split a plan's routes for building beside the base stage: the ones gate/up
    LoRA-A waits for, and the ones a second side stream builds beside it."""
    every = plan.route_requirements()
    own = plan.gate_up_a.route_requirements()
    rest = every - own
    # Raw routes are host-side views; only the others launch a GPU kernel.
    if rest <= {RouteRequirement.RAW_PER_EXPERT, RouteRequirement.RAW_SHARED_OUTER}:
        return every, frozenset()
    return own, rest


if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@dataclass(slots=True)
class _LoraStageState:
    rank: torch.Tensor | None = None
    delta: torch.Tensor | None = None


class MoeLoraBatch(msgspec.Struct, kw_only=True):
    gate_up_lora_a: torch.Tensor  # [L_cap, E_f, slices*R_phys, H]
    gate_up_lora_b: torch.Tensor  # [L_cap, E_local, slices*I, R_phys]
    down_lora_a: torch.Tensor  # [L_cap, E_local, R_phys, I]
    down_lora_b: torch.Tensor  # [L_cap, E_f_down, H, R_phys]
    token_lora_mapping: torch.Tensor  # [T] int, adapter slot per token (-1 = base)
    use_cuda_graph: bool = False  # Graph-stable storage for either graph family.
    is_prefill: bool = False  # MoE plan phase; target verification uses decode.

    @property
    def max_loras(self) -> int:
        return self.gate_up_lora_a.shape[0]


def _log_selection(key: tuple, plans: Mapping, providers: Mapping) -> None:
    """Log each distinct selection (key, rows, providers, recipe) once per process."""
    rows = {
        phase.name.lower(): [
            (row.max_tokens, row.name, row.base_gemm_rows) for row in schedule.variants
        ]
        for phase, schedule in plans.items()
    }
    provider_names = tuple(
        (base_rows, type(provider).__name__)
        for base_rows, provider in providers.items()
    )
    recipe = next(
        (
            provider.quant_info.recipe
            for provider in providers.values()
            if getattr(provider.quant_info, "recipe", None) is not None
        ),
        None,
    )
    architecture, family, vendor, act_scale, is_shared_outer, physical_rank = key
    logger.info_once(
        "MoE LoRA plans selected for %s %s/%s act_scale=%s recipe=%s %s rank %d: "
        "%s; providers %s",
        architecture,
        family,
        vendor,
        act_scale,
        recipe,
        "shared-outer" if is_shared_outer else "per-expert",
        physical_rank,
        str(rows),
        str(dict(provider_names)),
    )


def _epilogue_down_b(plan: MoePlan) -> bool:
    return plan.down_b is not None and plan.down_b.family is BFamily.EPILOGUE


class MoeLoraRunner:
    def __init__(
        self,
        *,
        providers: Mapping[str, MoeBaseProvider],
        top_k: int,
        routed_scaling_factor: float | None,
        activation: ActivationFn = ActivationFn.SILU,
        is_gated: bool = True,
        swiglu_limit: float | None = None,
        workspace: LoraWorkspace | None = None,
    ) -> None:
        if not providers:
            raise ValueError("a MoE LoRA runner needs at least one provider")
        self.providers = dict(providers)
        geometries = {
            (
                provider.hidden_size,
                provider.intermediate_size,
                provider.num_local_experts,
                provider.gate_up_slices,
            )
            for provider in self.providers.values()
        }
        if len(geometries) != 1:
            raise ValueError("providers of one layer must share resident geometry")
        (
            self.hidden_size,
            self.intermediate_size,
            self.num_local_experts,
            self.gate_up_slices,
        ) = next(iter(geometries))
        expected_slices = 2 if is_gated else 1
        if self.gate_up_slices != expected_slices:
            raise ValueError(
                f"provider exposes {self.gate_up_slices} gate/up slices "
                f"but is_gated={is_gated} needs {expected_slices}"
            )
        self.lora_delta_dtype = torch.bfloat16
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation
        self.is_gated = is_gated
        self.swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else None
        self.workspace = workspace if workspace is not None else LoraWorkspace()
        self.plans: dict[Phase, PlanSchedule] = {}
        # The adapter pools' rank; None serves base-only forwards.
        self.physical_rank: int | None = None
        # (provider, plan, shape key, layout) of the last forward; the next repeats it.
        self._stage_layout_cache: tuple | None = None
        # Bytes a stage slab baked in by a graph of each family (is_prefill) must hold.
        self._slab_reserve = {False: 0, True: 0}

    @property
    def derived_base_weights(self) -> str | None:
        reasons = dict.fromkeys(
            provider.derived_base_weights
            for provider in self.providers.values()
            if provider.derived_base_weights
        )
        return " and ".join(reasons) or None

    def release_source_scales(self, layer: FusedMoE) -> bool:
        """Drop raw E8M0 only after binding both projections and all row layouts."""
        from sglang.srt.lora.moe.quant_info import MoeLoraMxfp4A16QuantInfo
        from sglang.srt.runtime_context import (
            get_context,
            get_exec,
            get_model,
            remote_instance_transfer_engine_enabled,
        )

        if not all(
            p.contract.quant_info_cls is MoeLoraMxfp4A16QuantInfo
            for p in self.providers.values()
        ) or not set(_BASE_ONLY_ROWS.values()).issubset(self.providers):
            return False

        requested = envs.SGLANG_LORA_MXFP4_RELEASE_SCALES.get()
        if requested is False:
            return False
        ctx = get_context()
        if requested is None and not all(
            ctx.is_config_namespace_published(ns) for ns in ("exec", "model")
        ):
            return False
        # No existing exports, snapshots, or owners of the original addresses.
        cfg = get_exec()
        model = get_model()
        if (
            model.load_format
            not in ("auto", "safetensors", "fastsafetensors", "pt", "npcache", "dummy")
            or model.weight_cache_mode != "off"
            or remote_instance_transfer_engine_enabled()
            or cfg.moe.elastic_ep_backend is not None
            or cfg.features.enable_memory_saver
            or cfg.features.enable_weights_cpu_backup
            or cfg.offload.cpu_offload_gb > 0
            or cfg.offload.offload_group_size > 0
        ):
            if requested:
                raise ValueError("Releasing MXFP4 scales requires fixed local weights")
            return False

        names = ("w13_weight_scale_inv", "w2_weight_scale_inv")
        if not all(
            isinstance(getattr(layer, k, None), torch.nn.Parameter) for k in names
        ):
            if requested:
                raise ValueError("Expected original MXFP4 scale parameters")
            return False
        for name in names:
            setattr(layer, name, None)
        return True

    @classmethod
    def from_layer(
        cls,
        base_layer: FusedMoE,
        *,
        workspace: LoraWorkspace | None = None,
        is_shared_outer: bool,
        physical_rank: int | None,
    ) -> MoeLoraRunner:
        family = cls._admit(base_layer)
        weight_device = base_layer.w2_weight.device
        if weight_device.type != "cuda":
            raise NotImplementedError("MoE LoRA requires a CUDA layer")
        major, minor = torch.cuda.get_device_capability(weight_device)
        if major not in (9, 10):
            raise NotImplementedError(
                f"MoE LoRA supports SM90 and SM100 only; this device is "
                f"sm{major}{minor}. Its base GEMMs are WGMMA (SM90) and "
                "tcgen05 (SM100) kernels, and no other architecture implements "
                "either -- SM120 included, despite reporting a higher major."
            )
        config = base_layer.moe_runner_config
        activation = ActivationFn.parse(config.activation)
        vendor = resolve_vendor(
            family, get_moe_runner_backend().value.removeprefix("lora_"), base_layer
        )
        plans = {}
        variants = []
        if physical_rank is not None:
            architecture = architecture_for_capability(major)
            act_scale = (
                nvfp4_activation_scale_mode(base_layer)
                if family == "nvfp4"
                else "static"
            )
            plan_key = (
                architecture,
                family,
                vendor,
                act_scale,
                is_shared_outer,
                physical_rank,
            )
            plans = resolve_plans(
                architecture=architecture,
                is_shared_outer=is_shared_outer,
                physical_rank=physical_rank,
                activation=activation,
                hidden_size=int(base_layer.hidden_size),
                num_local_experts=int(base_layer.num_local_experts),
                quant_family=family,
                vendor=vendor,
                act_scale=act_scale,
            )
            variants = [v for sel in plans.values() for v in sel.variants]
            # Shared finalizers hold the rank reduction in one tile, tested up to 256.
            if physical_rank > 256 and any(
                sel.plan.finalize.family is not FinalizeFamily.MATERIALIZED
                for sel in variants
            ):
                raise ValueError(
                    f"the shared finalizes are capped at rank 256, got {physical_rank}"
                )
        base_rows = [sel.base_gemm_rows for sel in variants]
        if physical_rank is None or (family == "mxfp4" and vendor == "cutedsl_w4a16"):
            # Without the raw scales, metadata-free calls use the packed provider
            # for both phases, even when a custom plan binds only one layout.
            base_rows.extend(_BASE_ONLY_ROWS.values())
        quant_infos: dict[type, object] = {}
        bound_providers: dict[type[MoeBaseProvider], MoeBaseProvider] = {}
        providers: dict[str, MoeBaseProvider] = {}
        for rows in dict.fromkeys(base_rows):
            provider_cls = select_provider_cls(rows, family, vendor)
            if provider_cls not in bound_providers:
                quant_info_cls = provider_cls.contract.quant_info_cls
                if quant_info_cls not in quant_infos:
                    quant_infos[quant_info_cls] = quant_info_cls.from_layer(base_layer)
                bound_providers[provider_cls] = provider_cls(
                    quant_infos[quant_info_cls]
                )
            providers[rows] = bound_providers[provider_cls]
        runner = cls(
            providers=providers,
            top_k=int(config.top_k),
            routed_scaling_factor=config.routed_scaling_factor,
            activation=activation,
            is_gated=bool(config.is_gated),
            swiglu_limit=config.swiglu_limit,
            workspace=workspace,
        )
        for sel in variants:
            runner.validate_plan(sel.plan, base_gemm_rows=sel.base_gemm_rows)
            if _epilogue_down_b(sel.plan):
                runner.providers[sel.base_gemm_rows].enable_epilogue_down_lora(
                    physical_rank
                )
        runner.plans = dict(plans)
        runner.physical_rank = physical_rank
        if plans:
            _log_selection(plan_key, plans, runner.providers)
        return runner

    @classmethod
    def _admit(cls, base_layer: FusedMoE) -> str:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

        family = family_of_layer(base_layer)
        if not isinstance(base_layer.dispatcher, StandardDispatcher):
            raise NotImplementedError(
                "MoE LoRA currently requires the Standard dispatcher"
            )

        if base_layer.dispatcher.skip_local_expert_mapping:
            raise NotImplementedError(
                "MoE LoRA requires EP-local expert IDs at the runner "
                "boundary, but this dispatcher keeps global IDs"
            )
        if base_layer.should_fuse_routed_scaling_factor_in_topk:
            raise NotImplementedError(
                "MoE LoRA applies routed scaling exactly once in its own "
                "finalize; this layer already folds it into the top-k weights"
            )
        if getattr(base_layer, "with_bias", False):
            raise NotImplementedError(
                "MoE LoRA providers carry no expert biases; this layer has them"
            )

        config = base_layer.moe_runner_config
        # Membership by value: `str in Enum` raises TypeError before Python 3.12.
        supported_activation = config.activation in {fn.value for fn in ActivationFn}
        if (
            not supported_activation
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is not None
            or config.apply_router_weight_on_input
            or config.no_combine
            or config.num_fused_shared_experts
        ):
            raise NotImplementedError(
                "MoE LoRA supports SiLU or ReLU2 (gated or not) without "
                "fused shared experts, with route weighting owned by finalize"
            )
        limit = config.swiglu_limit
        if limit is not None and (
            config.activation != ActivationFn.SILU.value
            or not config.is_gated
            or not 0 < limit < math.inf
            or config.gemm1_beta is not None
        ):
            raise NotImplementedError(
                "Clamped SwiGLU requires gated SiLU with a finite positive "
                "swiglu_limit and no gemm1_beta"
            )
        return family

    def validate_plan(self, plan: MoePlan, *, base_gemm_rows: str) -> None:
        provider = self.providers[base_gemm_rows]
        if plan.act.activation is not self.activation:
            raise ValueError(
                f"plan activation {plan.act.activation.value} does not match "
                f"resident layer activation {self.activation.value}"
            )
        if _epilogue_down_b(plan) and not getattr(
            provider, "supports_epilogue_down_lora", False
        ):
            raise ValueError(
                f"the plan fuses down-B into the base GEMM epilogue, which "
                f"{provider.contract.key} does not implement"
            )

    def run(
        self,
        dispatch_output: StandardDispatchOutput,
        batch: MoeLoraBatch,
    ) -> StandardCombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        phase = Phase.PREFILL if batch.is_prefill else Phase.DECODE
        num_tokens = dispatch_output.hidden_states.shape[0]
        selected = self.plans[phase].for_tokens(num_tokens)
        launch_config = selected.tiles.config_for(num_tokens)

        provider = self.providers[selected.base_gemm_rows]
        hidden_states = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        assert TopKOutputChecker.format_is_standard(topk_output)

        if (
            batch.token_lora_mapping.ndim != 1
            or batch.token_lora_mapping.shape[0] != num_tokens
        ):
            raise RuntimeError(
                "MoE LoRA token/adapter assignment does not match the MoE "
                f"token domain: mapping has {batch.token_lora_mapping.shape[0]} rows "
                f"but the runner received {num_tokens}. Gather/remap "
                "assignments before MoE-DP execution."
            )

        self.workspace.begin_forward(
            graph_mode=batch.use_cuda_graph, is_prefill_graph=batch.is_prefill
        )
        layout = self._stage_layout(
            provider,
            selected,
            num_tokens,
            max_loras=batch.max_loras,
            gate_up_bridge=batch.gate_up_lora_a.shape[2],
            down_bridge=batch.down_lora_a.shape[2],
        )
        with self._stage_scope(
            layout, hidden_states.device, is_prefill=batch.is_prefill
        ):
            output = self._run_stages(
                selected,
                launch_config,
                provider,
                hidden_states,
                topk_output,
                batch,
                num_tokens,
            )
        return StandardCombineInput(hidden_states=output)

    def _run_stages(
        self,
        selected: SelectedPlan,
        launch_config: MoeLoraLaunchConfig,
        provider: MoeBaseProvider,
        hidden_states: torch.Tensor,
        topk_output,
        batch: MoeLoraBatch,
        num_tokens: int,
    ) -> torch.Tensor:
        topk_ids = topk_output.topk_ids
        routes, gate_up, base_gemm_state, gateup_out = self._run_gate_up(
            selected.plan,
            launch_config,
            provider,
            hidden_states,
            topk_ids,
            batch,
            num_tokens,
        )
        act_out, act_pairs = self._run_act(
            selected.plan,
            launch_config,
            provider,
            routes,
            base_gemm_state,
            gateup_out,
            gate_up,
            topk_ids,
            batch,
            num_tokens,
        )
        output = self._allocate_output(
            num_tokens=num_tokens,
            dtype=hidden_states.dtype,
            device=act_out.device,
        )
        down_out, down_rank, down_delta = self._run_down(
            selected.plan,
            launch_config,
            provider,
            routes,
            base_gemm_state,
            act_out,
            act_pairs,
            batch,
        )
        return self._run_finalize(
            selected.plan,
            launch_config,
            provider,
            routes,
            base_gemm_state,
            output,
            down_out,
            down_rank,
            down_delta,
            topk_output,
            batch,
            num_tokens,
        )

    def run_base_only(
        self,
        dispatch_output: StandardDispatchOutput,
        *,
        is_prefill: bool,
        use_cuda_graph: bool,
    ) -> StandardCombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        hidden_states = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        assert TopKOutputChecker.format_is_standard(topk_output)
        topk_ids = topk_output.topk_ids

        num_tokens = hidden_states.shape[0]
        output = self._allocate_output(
            num_tokens=num_tokens,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if num_tokens == 0:
            return StandardCombineInput(hidden_states=output)

        phase = Phase.PREFILL if is_prefill else Phase.DECODE
        provider = self.providers[_BASE_ONLY_ROWS[phase]]
        self.workspace.begin_forward(
            graph_mode=use_cuda_graph, is_prefill_graph=is_prefill
        )
        layout = self._stage_layout(provider, None, num_tokens)
        with self._stage_scope(layout, hidden_states.device, is_prefill=is_prefill):
            row_state = provider.prepare(
                hidden_states, topk_ids, self.top_k, self.workspace
            )
            gateup_out = self.workspace.stage(
                "base:gateup",
                provider.gateup_out_shape(row_state),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            provider.gateup(row_state, gateup_out)
            act_out = self.workspace.stage(
                "act:masked",
                provider.act_out_shape(row_state),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            provider.act_with_delta(
                row_state,
                gateup_out,
                None,
                topk_ids,
                act_out,
                None,
                activation=self.activation.value,
                swiglu_limit=self.swiglu_limit,
            )
            down_out = provider.down_output(row_state, self.workspace)
            provider.down(row_state, act_out, down_out)
            provider.finalize(
                row_state,
                down_out,
                topk_ids,
                topk_output.topk_weights,
                self.routed_scaling_factor,
                output,
            )
        return StandardCombineInput(hidden_states=output)

    def required_slab_bytes(
        self, num_tokens: int, *, is_prefill: bool, max_loras: int
    ) -> int:
        """Stage-slab bytes of one layer forward at this shape."""
        phase = Phase.PREFILL if is_prefill else Phase.DECODE
        schedule = self.plans.get(phase)
        selected = schedule.for_tokens(num_tokens) if schedule is not None else None
        rows = _BASE_ONLY_ROWS[phase] if selected is None else selected.base_gemm_rows
        rank = self.physical_rank or 0
        return self._stage_layout(
            self.providers[rows],
            selected,
            num_tokens,
            max_loras=max_loras,
            gate_up_bridge=self.gate_up_slices * rank,
            down_bridge=rank,
        ).nbytes

    def _max_slab_bytes_up_to(
        self, max_tokens: int, *, is_prefill: bool, max_loras: int
    ) -> int:
        """Largest slab in 1..max_tokens: non-decreasing within each tile rule,
        so the max is at max_tokens or a lower rule bound (e.g. larger SPLIT_K)."""
        selected = self.plans.get(Phase.PREFILL if is_prefill else Phase.DECODE)
        candidates = [max_tokens]
        if selected is not None:
            candidates.extend(b for b in selected.bounds if 0 < b < max_tokens)
        return max(
            self.required_slab_bytes(n, is_prefill=is_prefill, max_loras=max_loras)
            for n in candidates
        )

    def reserve_stage_slab(
        self,
        *,
        is_prefill: bool,
        max_tokens: int,
        decode_max_tokens: int = 0,
        max_loras: int,
    ) -> None:
        """Record the max slab bytes for this graph family (plus decode for prefill)."""
        reserve = self._max_slab_bytes_up_to(
            max_tokens, is_prefill=is_prefill, max_loras=max_loras
        )
        if is_prefill and decode_max_tokens > 0:
            reserve = max(
                reserve,
                self._max_slab_bytes_up_to(
                    decode_max_tokens, is_prefill=False, max_loras=max_loras
                ),
            )
        self._slab_reserve[is_prefill] = reserve

    def _stage_scope(
        self, layout: MoeStageLayout, device: torch.device, *, is_prefill: bool
    ):
        return self.workspace.stage_layer(
            layout, device, reserve=self._slab_reserve[is_prefill]
        )

    def _stage_layout(
        self,
        provider: MoeBaseProvider,
        selected: SelectedPlan | None,
        num_tokens: int,
        *,
        max_loras: int = 0,
        gate_up_bridge: int = 0,
        down_bridge: int = 0,
    ) -> MoeStageLayout:
        key = (num_tokens, max_loras, gate_up_bridge, down_bridge)
        cached = self._stage_layout_cache
        if (
            cached is not None
            and cached[0] is provider
            and cached[1] is selected
            and cached[2] == key
        ):
            return cached[3]
        layout = plan_moe_stage_layout(
            self._stage_specs(
                provider,
                selected,
                num_tokens,
                max_loras=max_loras,
                gate_up_bridge=gate_up_bridge,
                down_bridge=down_bridge,
            )
        )
        self._stage_layout_cache = (provider, selected, key, layout)
        return layout

    def _stage_specs(
        self,
        provider: MoeBaseProvider,
        selected: SelectedPlan | None,
        num_tokens: int,
        *,
        max_loras: int,
        gate_up_bridge: int,
        down_bridge: int,
    ) -> list[MoeStageSpec]:
        """Every stage buffer one layer forward takes, grouped by when it is live.
        ``selected`` None is the base-only forward."""
        lead = provider.stage_rows(num_tokens, self.top_k)
        pairs = num_tokens * self.top_k
        hidden, inter = self.hidden_size, self.intermediate_size
        plan = None if selected is None else selected.plan
        fused_act = plan is not None and plan.act.family is ActFamily.B_ACTIVATION
        specs = list(provider.stage_specs(lead, fused_act=fused_act))

        def add(group, name, shape, dtype=torch.bfloat16):
            specs.append(MoeStageSpec(group=group, name=name, shape=shape, dtype=dtype))

        def add_bridge(group, site, spec, width, *, output=True):
            rows = (
                num_tokens if spec.output_layout is BridgeLayout.TOKEN_MAJOR else pairs
            )
            if output:
                planes = (max_loras,) if spec.family is AFamily.TOKEN_DENSE else ()
                add(group, f"{site}:output", (*planes, rows, width))
            split_k = int(launch_config.for_a(spec.site).get("SPLIT_K", 1))
            if spec.family is AFamily.GROUPED and split_k > 1:
                add(group, f"{site}:partial", (split_k, rows, width), torch.float32)

        add(MoeStageGroup.GATE_UP, "base:gateup", (*lead, self.gate_up_slices * inter))
        add(MoeStageGroup.ACT, "act:masked", (*lead, inter))
        add(MoeStageGroup.DOWN, "base:down", (*lead, hidden))
        if plan is None:
            return specs

        launch_config = selected.tiles.config_for(num_tokens)
        epilogue = _epilogue_down_b(plan)
        add_bridge(MoeStageGroup.GATE_UP, "gate_up_a", plan.gate_up_a, gate_up_bridge)
        if plan.gate_up_b is not None:
            add(
                MoeStageGroup.GATE_UP,
                "gate_up_b:delta",
                (pairs, self.gate_up_slices * inter),
            )
        if not plan.down_a_uses_provider_rows:
            add(MoeStageGroup.ACT, "act:pairs", (num_tokens, self.top_k, inter))
        add_bridge(
            MoeStageGroup.DOWN, "down_a", plan.down_a, down_bridge, output=not epilogue
        )
        if epilogue:
            add(
                MoeStageGroup.DOWN,
                "down_epilogue:planes",
                (max_loras, math.prod(lead), -(-down_bridge // 16) * 16),
            )
        elif plan.down_b is not None and not plan.down_b_into_base:
            # Under down-A overlap, down-B runs after the join: the activation is dead.
            late = plan.down_overlap is DownOverlap.DOWN_A
            add(
                MoeStageGroup.TAIL if late else MoeStageGroup.DOWN,
                "down_b:delta",
                (pairs, hidden),
            )
        if plan.finalize.family is FinalizeFamily.SHARED_TOKEN_DELTA:
            add(
                MoeStageGroup.TAIL,
                "finalize:shared_token_rank",
                (num_tokens, down_bridge),
            )
            add(MoeStageGroup.TAIL, "finalize:shared_token_delta", (num_tokens, hidden))
        return specs

    def _run_a(
        self,
        launch_config: MoeLoraLaunchConfig,
        spec: ASpec,
        input: torch.Tensor,
        weight: torch.Tensor,
        routes: MoeLoraRoutes,
        name: str,
        *,
        pair_to_row: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
        place_rows: bool = False,
    ) -> torch.Tensor:
        """With place_rows, store pair p at pair_to_row[p] in its slot plane."""
        if spec.family is AFamily.TOKEN_GROUPED:
            route = routes.shared_token
            if route is None:
                raise ValueError("shared token route was not constructed")
        elif spec.family in (AFamily.PER_ROW, AFamily.TOKEN_DENSE):
            route = routes.raw(spec.is_shared_outer)
        else:
            route = routes.aligned(spec.is_shared_outer)
        num_output_rows = (
            route.num_tokens
            if spec.output_layout is BridgeLayout.TOKEN_MAJOR
            else route.num_rows
        )
        shape: tuple[int, ...] = (num_output_rows, weight.shape[1])
        if spec.family is AFamily.TOKEN_DENSE:
            # One bridge plane per resident slot; per-row B indexes the planes.
            shape = (route.max_loras, num_output_rows, weight.shape[1])
        if output is None:
            output = self.workspace.stage(
                f"{name}:output",
                shape,
                dtype=self.lora_delta_dtype,
                device=input.device,
            )
        config = launch_config.for_a(spec.site)
        pair_input = spec.site is Site.DOWN
        match spec.family.value:
            case "token_grouped":
                grouped_lora_a(input, weight, output, route, config=config)
            case "grouped":
                partial = counters = None
                split_k = int(config.get("SPLIT_K", 1))
                if split_k > 1:
                    # Serial split-K: the last arrival sums the FP32 planes and
                    # resets its counter for the next graph replay.
                    partial = self.workspace.stage(
                        f"{name}:partial",
                        (split_k, num_output_rows, weight.shape[1]),
                        dtype=torch.float32,
                        device=input.device,
                    )
                    tiles = (
                        triton.cdiv(route.sorted_pair_ids.numel(), route.block_size)
                        * shrink_column_tiles(
                            int(config["BLOCK_SIZE_N"]), weight.shape[1], 1, False
                        )[1]
                    )
                    counters = self.workspace.tensor(
                        f"{name}:splitk_counters",
                        (tiles,),
                        dtype=torch.int32,
                        device=input.device,
                        zero_on_first_allocation=True,
                    )
                grouped_lora_a(
                    input,
                    weight,
                    output,
                    route,
                    config=config,
                    pair_input=pair_input,
                    pair_to_row=pair_to_row,
                    partial=partial,
                    counters=counters,
                    place_rows=place_rows,
                )
            case "per_row":
                per_row_lora_a(
                    input, weight, output, route, config=config, pair_input=pair_input
                )
            case "token_dense":
                torch.matmul(
                    input,
                    weight.transpose(1, 2),
                    out=output.view(weight.shape[0], input.shape[0], weight.shape[1]),
                )
            case family:
                raise NotImplementedError(f"no LoRA-A executor for {family!r}")
        return output

    def _run_b(
        self,
        launch_config: MoeLoraLaunchConfig,
        spec: BSpec,
        bridge: torch.Tensor,
        weight: torch.Tensor,
        destination: torch.Tensor,
        routes: MoeLoraRoutes,
        *,
        slot_planes: bool = False,
    ) -> None:
        route = (
            routes.raw(spec.is_shared_outer)
            if spec.family is BFamily.PER_ROW
            else routes.aligned(spec.is_shared_outer)
        )
        config = launch_config.for_b(spec.site)
        if spec.site is Site.GATE_UP:
            width = weight.shape[1] // self.gate_up_slices
            offsets = tuple(slice_id * width for slice_id in range(self.gate_up_slices))
        else:
            offsets = (0,)
        run_lora_b(
            spec,
            bridge=bridge,
            weight=weight,
            destination=destination,
            routing=route,
            destination_offsets=offsets,
            config=config,
            pair_bridge=spec.input_layout is BridgeLayout.PAIR_MAJOR,
            slot_planes=slot_planes,
        )

    def _run_gate_up(
        self,
        plan: MoePlan,
        launch_config: MoeLoraLaunchConfig,
        provider: MoeBaseProvider,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        batch: MoeLoraBatch,
        num_tokens: int,
    ) -> tuple[MoeLoraRoutes, _LoraStageState, object, torch.Tensor]:
        state = _LoraStageState()
        routes = MoeLoraRoutes()
        build_routes = functools.partial(
            build_moe_routes,
            plan,
            topk_ids=topk_ids,
            token_lora_mapping=batch.token_lora_mapping,
            num_local_experts=self.num_local_experts,
            max_loras=batch.max_loras,
            block_size=launch_config.routing_block_size,
            workspace=self.workspace,
            out=routes,
        )
        if (
            plan.route_builder is RouteBuilderFamily.BESIDE_BASE
            and plan.gate_up_overlap is not GateUpOverlap.NONE
            and provider.routes_beside_base
        ):
            a_routes, other_routes = _beside_base_routes(plan)
        else:
            build_routes()
            a_routes = other_routes = None

        def gate_up_a() -> None:
            if a_routes:
                build_routes(requirements=a_routes)
            state.rank = self._run_a(
                launch_config,
                plan.gate_up_a,
                hidden_states,
                batch.gate_up_lora_a.flatten(0, 1),
                routes,
                "gate_up_a",
            )

        def gate_up_b() -> None:
            delta = self.workspace.stage(
                "gate_up_b:delta",
                (
                    num_tokens * self.top_k,
                    self.gate_up_slices * self.intermediate_size,
                ),
                dtype=self.lora_delta_dtype,
                device=state.rank.device,
            )
            self._run_b(
                launch_config,
                plan.gate_up_b,
                state.rank,
                batch.gate_up_lora_b.flatten(0, 1),
                delta,
                routes,
                slot_planes=plan.gate_up_a.family is AFamily.TOKEN_DENSE,
            )
            state.delta = delta

        def base() -> tuple[object, torch.Tensor]:
            base_gemm_state = provider.prepare(
                hidden_states,
                topk_ids,
                self.top_k,
                self.workspace,
            )
            gateup_out = self.workspace.stage(
                "base:gateup",
                provider.gateup_out_shape(base_gemm_state),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            provider.gateup(base_gemm_state, gateup_out)
            return base_gemm_state, gateup_out

        side_a = gate_up_a
        if other_routes:
            side_a = functools.partial(
                self.workspace.run_parallel,
                name="route:beside_a",
                device=hidden_states.device,
                compute=gate_up_a,
                side=lambda: build_routes(requirements=other_routes),
            )
        if plan.gate_up_overlap is GateUpOverlap.NONE:
            gate_up_a()
            if plan.gate_up_b is not None:
                gate_up_b()
            base_gemm_state, gateup = base()
        elif plan.gate_up_overlap is GateUpOverlap.GATE_UP_A:
            base_gemm_state, gateup = self.workspace.run_parallel(
                name=plan.gate_up_overlap.value,
                device=hidden_states.device,
                compute=base,
                side=side_a,
            )
            if plan.gate_up_b is not None:
                gate_up_b()
        else:

            def gate_up_a_b() -> None:
                side_a()
                gate_up_b()

            base_gemm_state, gateup = self.workspace.run_parallel(
                name=plan.gate_up_overlap.value,
                device=hidden_states.device,
                compute=base,
                side=gate_up_a_b,
            )
        return routes, state, base_gemm_state, gateup

    def _run_act(
        self,
        plan: MoePlan,
        launch_config: MoeLoraLaunchConfig,
        provider: MoeBaseProvider,
        routes: MoeLoraRoutes,
        base_gemm_state,
        gateup_out: torch.Tensor,
        gate_up: _LoraStageState,
        topk_ids: torch.Tensor,
        batch: MoeLoraBatch,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        act_out = self.workspace.stage(
            "act:masked",
            provider.act_out_shape(base_gemm_state),
            dtype=torch.bfloat16,
            device=gateup_out.device,
        )
        act_pairs = (
            self.workspace.stage(
                "act:pairs",
                (num_tokens, self.top_k, provider.intermediate_size),
                dtype=torch.bfloat16,
                device=gateup_out.device,
            )
            if not plan.down_a_uses_provider_rows
            else None
        )
        if plan.act.family is ActFamily.MATERIALIZED:
            provider.act_with_delta(
                base_gemm_state,
                gateup_out,
                gate_up.delta.view(
                    num_tokens,
                    self.top_k,
                    provider.gate_up_slices * provider.intermediate_size,
                ),
                topk_ids,
                act_out,
                act_pairs,
                activation=self.activation.value,
                swiglu_limit=self.swiglu_limit,
            )
        else:
            provider.fused_act(
                base_gemm_state,
                activation=self.activation.value,
                swiglu_limit=self.swiglu_limit,
                base_gateup=gateup_out,
                act_rows=act_out,
                act_pairs=act_pairs,
                routing=routes.aligned(False),
                config=launch_config.for_act(plan.act.family),
                bridge_gateup=gate_up.rank,
                b_gate_up=batch.gate_up_lora_b.flatten(0, 1),
                bridge_top_k=(
                    self.top_k
                    if plan.gate_up_a.output_layout is BridgeLayout.TOKEN_MAJOR
                    else 1
                ),
            )
        return act_out, act_pairs

    def _run_down(
        self,
        plan: MoePlan,
        launch_config: MoeLoraLaunchConfig,
        provider: MoeBaseProvider,
        routes: MoeLoraRoutes,
        base_gemm_state,
        act_out: torch.Tensor,
        act_pairs: torch.Tensor | None,
        batch: MoeLoraBatch,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        state = _LoraStageState()

        def down_a(*, row_planes: torch.Tensor | None = None) -> None:
            rows = act_out if act_pairs is None else act_pairs
            state.rank = self._run_a(
                launch_config,
                plan.down_a,
                rows.view(-1, self.intermediate_size),
                batch.down_lora_a.flatten(0, 1),
                routes,
                "down_a",
                pair_to_row=base_gemm_state.pair_to_row if act_pairs is None else None,
                output=row_planes,
                place_rows=row_planes is not None,
            )

        def down_b() -> None:
            delta = self.workspace.stage(
                "down_b:delta",
                (state.rank.shape[0], self.hidden_size),
                dtype=self.lora_delta_dtype,
                device=state.rank.device,
            )
            self._run_b(
                launch_config,
                plan.down_b,
                state.rank,
                batch.down_lora_b.flatten(0, 1),
                delta,
                routes,
            )
            state.delta = delta

        def down_b_into_base(down_out: torch.Tensor) -> None:
            invoke_down_b_into_base(
                down_rows=down_out.view(-1, provider.hidden_size),
                pair_to_row=base_gemm_state.pair_to_row,
                bridge=state.rank,
                b_down=batch.down_lora_b.flatten(0, 1),
                # In-place B requires aligned rows even when the selected family is raw.
                routing=routes.aligned(plan.down_b.is_shared_outer),
                config=launch_config.for_b(plan.down_b.site),
            )

        def base() -> torch.Tensor:
            down_out = provider.down_output(base_gemm_state, self.workspace)
            provider.down(base_gemm_state, act_out, down_out)
            return down_out

        if _epilogue_down_b(plan):
            # The base down GEMM consumes the provider-ordered A bridge.
            weights = batch.down_lora_b.flatten(0, 1)
            planes = provider.epilogue_down_lora_planes(
                base_gemm_state,
                self.workspace,
                max_loras=batch.max_loras,
                rank=weights.shape[-1],
            )
            down_a(row_planes=planes)
            slots = self._slots_used(batch)
            down_out = provider.down_output(base_gemm_state, self.workspace)
            provider.down(
                base_gemm_state, act_out, down_out, lora=(weights, planes, slots)
            )
            return down_out, state.rank, None

        if plan.down_overlap is DownOverlap.NONE:
            down_a()
            if plan.down_b_into_base:
                down_out = base()
                down_b_into_base(down_out)
            else:
                if plan.down_b is not None:
                    down_b()
                down_out = base()
        elif plan.down_overlap is DownOverlap.DOWN_A:
            down_out = self.workspace.run_parallel(
                name=plan.down_overlap.value,
                device=act_out.device,
                compute=base,
                side=down_a,
                compute_first=provider.down_gemm_first,
            )
            if plan.down_b_into_base:
                down_b_into_base(down_out)
            elif plan.down_b is not None:
                down_b()
        else:

            def down_a_b() -> None:
                down_a()
                down_b()

            down_out = self.workspace.run_parallel(
                name=plan.down_overlap.value,
                device=act_out.device,
                compute=base,
                side=down_a_b,
                compute_first=provider.down_gemm_first,
            )

        return down_out, state.rank, state.delta

    def _slots_used(self, batch: MoeLoraBatch) -> torch.Tensor:
        """int32 [1 + max_loras]: the count of slots the batch uses, then those slots in
        ascending order; built once per forward and mapping, replayed inside graphs."""
        mapping = batch.token_lora_mapping

        def build():
            slots = self.workspace.tensor(
                "lora:slots_used",
                (1 + batch.max_loras,),
                dtype=torch.int32,
                device=mapping.device,
            )
            used_slot_list(mapping, batch.max_loras, slots)
            return slots

        return self.workspace.route(mapping, ("slots_used",), build)

    def _allocate_output(
        self,
        *,
        num_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            use_symmetric_memory,
        )
        from sglang.srt.layers.dp_attention import is_allocation_symmetric
        from sglang.srt.runtime_context import get_parallel

        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            return torch.empty(
                (num_tokens, self.hidden_size),
                dtype=dtype,
                device=device,
            )

    def _run_finalize(
        self,
        plan: MoePlan,
        launch_config: MoeLoraLaunchConfig,
        provider: MoeBaseProvider,
        routes: MoeLoraRoutes,
        base_gemm_state,
        output: torch.Tensor,
        down_out: torch.Tensor,
        down_rank: torch.Tensor,
        down_delta: torch.Tensor | None,
        topk_output,
        batch: MoeLoraBatch,
        num_tokens: int,
    ) -> torch.Tensor:
        if plan.finalize.family is FinalizeFamily.MATERIALIZED:
            provider.finalize(
                base_gemm_state,
                down_out,
                topk_output.topk_ids,
                topk_output.topk_weights,
                self.routed_scaling_factor,
                output,
                lora_delta=(
                    None
                    if plan.down_b_into_base or _epilogue_down_b(plan)
                    else down_delta.view(num_tokens, self.top_k, self.hidden_size)
                ),
            )
            return output

        provider.shared_outer_finalize(
            base_gemm_state,
            down_rows=down_out,
            bridge=down_rank,
            b_down=batch.down_lora_b.flatten(0, 1),
            routing=routes.raw(plan.finalize.is_shared_outer),
            topk_weights=topk_output.topk_weights,
            routed_scaling_factor=self.routed_scaling_factor,
            output=output,
            family=plan.finalize.family,
            launch_config=launch_config,
            workspace=self.workspace,
            token_route=routes.shared_token,
        )
        return output
