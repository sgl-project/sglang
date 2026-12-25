from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Mapping, MutableMapping, Protocol, Sequence

import msgspec
import torch
import torch.nn as nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
    is_resident_layerwise_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    SNAPSHOT_OFFLOAD,
    ComponentResidencyError,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentOffloadStrategy,
    ComponentResidencyStrategy,
    LayerwiseOffloadStrategy,
    ResidentStrategy,
    SnapshotOffloadStrategy,
    is_fsdp_managed_module,
    prefetch_fits_device_memory,
)
from sglang.multimodal_gen.runtime.observability.nvtx_pytorch_hooks import (
    DiffusionNvtxHooks,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclass(slots=True)
class ComponentUse:
    """One ordered stage access to a pipeline component."""

    stage_name: str
    component_name: str
    phase: str | None = None
    preferred_ready_after_request: bool = False
    allow_prefetch: bool = True
    memory_intensive: bool = False
    target_dtype: torch.dtype | None = None
    keep_ready_after_warmup: bool = False
    # Stay on GPU after a real request (preferred_* still offloads).
    keep_ready_after_request: bool = False
    start_at_stage_entry: bool = True
    # Layerwise components release their resident set when the use ends, which
    # is right for a DiT (one use spans every denoise step) and buys nothing for
    # a component used once per forward. Set this when something that knows the
    # pipeline's per-phase headroom has decided the room is better spent holding
    # the set until this component runs again.
    retain_resident_layers: bool = False
    # If True, skip keep-single-DiT and run finish_use after this interval.
    release_after_use: bool = False
    # H2D / restore this use on the request tail. Default off.
    prefetch_after_request: bool = False
    # Skip empty_cache after this use D2H.
    skip_empty_cache_on_release: bool = False


@dataclass(slots=True)
class ResidencyState:
    """Request-local state shared with component strategies."""

    stages: Sequence["ComponentResidencyStage"] = ()
    stage_index: int = -1
    stage_name: str | None = None
    next_stage_name: str | None = None
    current_use: ComponentUse | None = None
    future_uses: tuple[ComponentUse, ...] = ()
    batch_is_warmup: bool = False


class WarmupPhasePeak(msgspec.Struct, frozen=True):
    """Peak allocator bytes of one warmup phase and the components it held."""

    # components whose complete weights were on the device during the phase
    active_components: tuple[str, ...]
    allocated_bytes: int
    used_components: tuple[str, ...] = ()
    prefetched_components: tuple[str, ...] = ()
    full_weight_transition_components: tuple[str, ...] = ()
    reserved_bytes: int = 0

    def merged(self, other: "WarmupPhasePeak") -> "WarmupPhasePeak":
        """The same phase entered twice: its larger peak, with what both held."""
        return WarmupPhasePeak(
            active_components=_common(self.active_components, other.active_components),
            allocated_bytes=max(self.allocated_bytes, other.allocated_bytes),
            used_components=_common(self.used_components, other.used_components),
            prefetched_components=_common(
                self.prefetched_components, other.prefetched_components
            ),
            full_weight_transition_components=_common(
                self.full_weight_transition_components,
                other.full_weight_transition_components,
            ),
            reserved_bytes=max(self.reserved_bytes, other.reserved_bytes),
        )


def _common(first: tuple[str, ...], second: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(set(first) & set(second)))


def _sorted_names(names: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(names)))


class ResidencyBatch(Protocol):
    is_warmup: bool


class ComponentResidencyStage(Protocol):
    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]: ...


class ComponentResidencyPipeline(Protocol):
    modules: Mapping[str, object]
    _stage_name_mapping: Mapping[str, ComponentResidencyStage]
    component_residency_strategies: MutableMapping[str, "ComponentResidencyStrategy"]


def build_component_residency_strategy(
    component_name: str,
    module: nn.Module,
    server_args: ServerArgs,
    *,
    pin_budget: HostPinBudget | None = None,
    keep_load_dtype: bool = False,
) -> ComponentResidencyStrategy:
    strategy = _build_residency_strategy(
        component_name, module, server_args, pin_budget=pin_budget
    )
    strategy.keep_load_dtype = keep_load_dtype
    return strategy


def _build_residency_strategy(
    component_name: str,
    module: nn.Module,
    server_args: ServerArgs,
    *,
    pin_budget: HostPinBudget | None,
) -> ComponentResidencyStrategy:
    residency_mode = server_args.residency_mode(component_name)
    if is_layerwise_offloaded_module(module):
        return LayerwiseOffloadStrategy()
    if residency_mode == LAYERWISE_OFFLOAD:
        raise ComponentResidencyError(
            f"Component {component_name!r} resolved to layerwise-offload, but its "
            "loaded module did not enable layerwise offload"
        )
    if residency_mode in (
        COMPONENT_OFFLOAD,
        SNAPSHOT_OFFLOAD,
    ) and is_fsdp_managed_module(module):
        raise ComponentResidencyError(
            f"Component {component_name!r} resolved to {residency_mode}, but it "
            "was loaded as an FSDP-managed module"
        )
    if residency_mode == SNAPSHOT_OFFLOAD:
        return SnapshotOffloadStrategy(pin_budget=pin_budget)
    if (
        not current_platform.is_mps()
        and not is_fsdp_managed_module(module)
        and residency_mode == COMPONENT_OFFLOAD
    ):
        return ComponentOffloadStrategy()
    return ResidentStrategy()


class ComponentResidencyManager:
    """Coordinate component placement over a sequential request timeline."""

    def __init__(
        self, pipeline: ComponentResidencyPipeline, server_args: ServerArgs
    ) -> None:
        self.pipeline = pipeline
        self.server_args = server_args
        self.state = ResidencyState()
        self._host_pin_budget: HostPinBudget | None = None
        self._stage_names_by_id: dict[int, str] = {}
        self._stage_uses_by_index: list[tuple[ComponentUse, ...]] = []
        self._ordered_uses: tuple[ComponentUse, ...] = ()
        self._current_use_index: int = -1
        self._active_use: ComponentUse | None = None
        self._active_use_module: nn.Module | None = None
        self._stage_shared_uses: dict[str, ComponentUse] = {}
        self._active_nvtx_key: tuple[str, str, str | None] | None = None
        self._nvtx_hooks_by_use_key: dict[
            tuple[str, str, str | None], tuple[int, DiffusionNvtxHooks]
        ] = {}
        self._prefetched_use_keys: set[tuple[str, str, str | None]] = set()
        self._custom_strategies: dict[str, ComponentResidencyStrategy] = dict(
            pipeline.component_residency_strategies
        )
        self._strategy_cache: dict[
            str, tuple[nn.Module, ComponentResidencyStrategy]
        ] = {}
        self._uses_seen: dict[str, ComponentUse] = {}
        self._modules_seen: dict[str, nn.Module] = {}
        self._track_warmup_memory = False
        self._warmup_phase_key: str | None = None
        # the current phase's components; its peak is filled in when it ends
        self._warmup_phase_layout = WarmupPhasePeak((), 0)
        self._warmup_phase_occurrences: dict[str, int] = {}
        self._warmup_phase_peaks: dict[str, WarmupPhasePeak] = {}
        self._completed_warmup_phase_peaks: dict[str, WarmupPhasePeak] = {}
        self._debug_requests_seen = 0

    @property
    def host_pin_budget(self) -> HostPinBudget:
        # measure headroom after loading, when the first offload path needs it;
        # layerwise stores and weight snapshots spend from this worker's ledger
        if self._host_pin_budget is None:
            ledger = getattr(self.server_args, "host_pin_budget", None)
            self._host_pin_budget = (
                ledger()
                if callable(ledger)
                else HostPinBudget(
                    node_local_ranks=self.server_args.node_local_gpu_worker_count
                )
            )
        return self._host_pin_budget

    def _declared_dtypes(self) -> dict[str, set[torch.dtype | None]]:
        found: dict[str, set[torch.dtype | None]] = {}
        for name, stage in self.pipeline._stage_name_mapping.items():
            for use in stage.component_uses(self.server_args, name):
                found.setdefault(use.component_name, set()).add(use.target_dtype)
        return found

    def declared_use_dtypes(self) -> dict[str, torch.dtype]:
        """Each component's dtype where all of its declared uses name the same one."""
        return {
            component_name: next(iter(dtypes))
            for component_name, dtypes in self._declared_dtypes().items()
            if len(dtypes) == 1 and None not in dtypes
        }

    def _uses_disagree_on_dtype(self, component_name: str) -> bool:
        dtypes = self._declared_dtypes().get(component_name, set())
        return len(dtypes - {None}) > 1

    def refresh_pipeline(self, pipeline: ComponentResidencyPipeline) -> None:
        custom_strategies = dict(pipeline.component_residency_strategies)
        if pipeline is not self.pipeline:
            self._host_pin_budget = None
            self._remove_nvtx_hooks()
            self._strategy_cache.clear()
            self._active_use = None
            self._active_use_module = None
            self._stage_shared_uses.clear()
            self._uses_seen.clear()
            self._modules_seen.clear()
            self._prefetched_use_keys.clear()
        elif custom_strategies != self._custom_strategies:
            self._strategy_cache.clear()
        self.pipeline = pipeline
        self._custom_strategies = custom_strategies
        self._stage_names_by_id = {
            id(stage): name for name, stage in pipeline._stage_name_mapping.items()
        }

    def refresh_server_args(self, server_args: ServerArgs) -> None:
        if server_args is not self.server_args:
            self._strategy_cache.clear()
        self.server_args = server_args

    def invalidate_component_strategies(self, component_names: Iterable[str]) -> None:
        """Drop cached strategies after residency changed on the same ServerArgs."""
        for component_name in component_names:
            self._strategy_cache.pop(component_name, None)

    def declared_stage_uses(
        self,
        stages: Sequence[ComponentResidencyStage],
        server_args: ServerArgs,
    ) -> tuple[tuple[ComponentUse, ...], ...]:
        """Resolve the stage timeline without starting a request."""
        return tuple(
            tuple(stage.component_uses(server_args, self.stage_name(stage)))
            for stage in stages
        )

    def components_with_mixed_use_dtypes(
        self,
        stages: Sequence[ComponentResidencyStage] | None = None,
        server_args: ServerArgs | None = None,
    ) -> set[str]:
        """Components whose uses request more than one dtype.

        Layerwise stores keep one fixed dtype while resident placement honors
        each use's dtype, so switching such a component changes its numerics.
        """
        if stages is None:
            ordered_uses = self._ordered_uses
        else:
            server_args = self.server_args if server_args is None else server_args
            ordered_uses = tuple(
                use
                for uses in self.declared_stage_uses(stages, server_args)
                for use in uses
            )
        dtypes_by_component: dict[str, set[torch.dtype | None]] = {}
        for use in ordered_uses:
            dtypes_by_component.setdefault(use.component_name, set()).add(
                use.target_dtype
            )
        return {
            component_name
            for component_name, dtypes in dtypes_by_component.items()
            if len(dtypes) > 1
        }

    def placement_modules(self) -> dict[str, object]:
        """Every module placement planning can move, including lazily built ones.

        Pipeline-owned modules win over ones seen earlier in the request.
        """
        modules = dict(self._modules_seen)
        modules.update(self.pipeline.modules)
        return modules

    def begin_request(
        self,
        stages: Sequence[ComponentResidencyStage],
        batch: ResidencyBatch | list[ResidencyBatch],
        server_args: ServerArgs,
    ) -> None:
        self.refresh_server_args(server_args)
        self.state = ResidencyState(
            stages=stages,
            batch_is_warmup=self._is_warmup_batch(batch),
        )
        self._active_use = None
        self._active_use_module = None
        self._stage_shared_uses.clear()
        self._disable_active_nvtx()
        self._current_use_index = -1
        self._prefetched_use_keys.clear()
        self._uses_seen.clear()
        self._modules_seen.clear()
        self._stage_uses_by_index = list(self.declared_stage_uses(stages, server_args))
        self._ordered_uses = tuple(
            use for uses in self._stage_uses_by_index for use in uses
        )
        self._track_warmup_memory = (
            self.state.batch_is_warmup
            and self.server_args.pipeline_config.supports_auto_residency
            and current_platform.is_cuda()
            and torch.get_device_module().is_available()
        )
        self._warmup_phase_key = None
        self._warmup_phase_occurrences = {}
        self._warmup_phase_peaks = {}
        self._completed_warmup_phase_peaks = {}
        if self._track_warmup_memory:
            # GPUWorker reset the request peak before entering the pipeline.
            # Start the first interval without another reset so preprocessing
            # before stage 0 remains part of the placement constraints.
            self._warmup_phase_key = "request:before-stage"
            self._warmup_phase_layout = WarmupPhasePeak(
                self._warmup_active_components(), 0
            )
        self._validate_explicit_nonresident_components()

    def _validate_explicit_nonresident_components(self) -> None:
        """Reject explicit offload selectors with no request-time use site.

        Component placement is enacted by the request timeline, not merely by
        choosing an initial load device. An explicit non-resident module with
        no declared ``ComponentUse`` would otherwise be accepted but never
        moved to the device before a forward pass.
        """
        if (
            not isinstance(self.server_args, ServerArgs)
            or not self.server_args.component_residency
        ):
            return

        # sequential multi-output execution runs subsets of the full pipeline
        declared_components = {
            use.component_name
            for name, stage in self.pipeline._stage_name_mapping.items()
            for use in stage.component_uses(self.server_args, name)
        }
        unmanaged_components = sorted(
            component_name
            for component_name, module in self.pipeline.modules.items()
            if isinstance(module, nn.Module)
            and self.server_args.explicit_residency_mode(component_name)
            in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, LAYERWISE_OFFLOAD)
            and component_name not in declared_components
        )
        if unmanaged_components:
            names = ", ".join(repr(name) for name in unmanaged_components)
            raise ComponentResidencyError(
                "Explicit component residency requires "
                f"{names} to have a request-time ComponentUse declaration; "
                "none appears in this pipeline"
            )

    @staticmethod
    def _is_warmup_batch(batch: ResidencyBatch | list[ResidencyBatch]) -> bool:
        if isinstance(batch, list):
            return bool(batch) and all(item.is_warmup for item in batch)
        return batch.is_warmup

    def before_stage(
        self,
        stage: ComponentResidencyStage,
        stage_index: int,
        batch: ResidencyBatch,
        server_args: ServerArgs,
    ) -> None:
        self.state.stage_index = stage_index
        self.state.stage_name = self.stage_name(stage)
        self.state.next_stage_name = self._next_stage_name(stage_index)
        self._stage_shared_uses.clear()
        if self._track_warmup_memory:
            self._begin_warmup_phase(f"{stage_index}:{self.state.stage_name}:setup")

    @contextmanager
    def full_weight_transition(self, component_names: Iterable[str]) -> Iterator[None]:
        """Measure request logic that temporarily materializes complete weights."""
        names = _sorted_names(component_names)
        if not self._track_warmup_memory or not names:
            yield
            return
        previous_key = self._warmup_phase_key
        previous_layout = self._warmup_phase_layout
        self._begin_warmup_phase(
            f"{self.state.stage_index}:{self.state.stage_name}:"
            f"full-weight-transition:{','.join(names)}",
            full_weight_transition_components=names,
        )
        try:
            yield
        finally:
            if previous_key is None:
                self._record_warmup_phase_peak()
                self._warmup_phase_key = None
            else:
                # the interrupted phase continues under its own key
                self._enter_warmup_phase(previous_key, previous_layout)

    def begin_stage(self) -> None:
        """Prepare a stage that declares one uninterrupted component use."""
        stage_uses = self._stage_uses_by_index[self.state.stage_index]
        if len(stage_uses) == 1 and stage_uses[0].start_at_stage_entry:
            self.begin_use(stage_uses[0])

    def end_stage(self) -> None:
        """Close the component interval owned by the current stage."""
        self._record_warmup_phase_peak()
        self._release_unconsumed_stage_prefetches()
        if self._active_use is None:
            self._stage_shared_uses.clear()
            return
        if self._active_use.stage_name != self.state.stage_name:
            self._stage_shared_uses.clear()
            return
        if self.state.future_uses and self._same_use(
            self._active_use, self.state.future_uses[0]
        ):
            self._stage_shared_uses.clear()
            return
        self.finish_active_use(prefetch_next=False)
        self._stage_shared_uses.clear()
        self._prefetch_next_memory_intensive_use(skip_stage=self.state.stage_name)

    def begin_use(self, use: ComponentUse, module: nn.Module | None = None) -> None:
        """Begin one sequential component use interval.

        Repeated calls for the same component/phase extend the active interval.
        """
        if self._active_use is not None and self._same_use(self._active_use, use):
            previous_use = self._active_use
            if self._use_key(self._active_use) != self._use_key(use):
                self._mark_current_use(use)
                self._active_use = use
                self.state.current_use = use
            active_module = module
            if active_module is None:
                active_module = self._active_use_module
            if active_module is None:
                active_module = self.get_module(use.component_name)
            module_changed = (
                self._active_use_module is not None
                and active_module is not self._active_use_module
            )
            requires_prepare = active_module is not None and (
                self._active_use_module is None
                or module_changed
                or use.target_dtype != previous_use.target_dtype
            )
            if module_changed:
                self._begin_warmup_transition(previous_use, None)
                self._disable_active_nvtx()
                self._finish_use(
                    previous_use,
                    module=self._active_use_module,
                    keep_on_warmup=False,
                    force=True,
                )
                self._begin_warmup_transition(None, use)
            elif requires_prepare:
                self._begin_warmup_transition(previous_use, use)
            if requires_prepare:
                active_module = self._prepare_forward_use(use, module=active_module)
                self._begin_warmup_use(use)
                self._active_use = use
                self._active_use_module = active_module
                self.state.current_use = use
            self._enable_nvtx_for_use(use, active_module)
            return
        if self._active_use is not None:
            self._begin_warmup_transition(self._active_use, None)
            self._disable_active_nvtx()
            self._finish_use(
                self._active_use,
                module=self._active_use_module,
                keep_on_warmup=self._active_use.keep_ready_after_warmup,
            )
            self._active_use = None
            self._active_use_module = None
            self.state.current_use = None
        self._begin_warmup_transition(None, use)
        self._mark_current_use(use)
        module = self._prepare_forward_use(use, module=module)
        self._begin_warmup_use(use)
        self._active_use = use
        self._active_use_module = module
        self._enable_nvtx_for_use(use, module)
        self._prefetch_next_memory_intensive_use()

    def end_use(self, use: ComponentUse, module: nn.Module | None = None) -> None:
        """End one sequential component use interval."""
        if self._active_use is None or not self._same_use(self._active_use, use):
            return
        self._begin_warmup_transition(self._active_use, None)
        self._disable_active_nvtx()
        self._finish_use(
            self._active_use,
            module=(
                self._active_use_module
                if self._active_use_module is not None
                else module
            ),
            keep_on_warmup=self._active_use.keep_ready_after_warmup,
        )
        self._active_use = None
        self._active_use_module = None
        self.state.current_use = None
        self._begin_warmup_between_uses()
        self._prefetch_next_memory_intensive_use()

    @contextmanager
    def use_component(
        self, use: ComponentUse, module: nn.Module | None = None
    ) -> Iterator[nn.Module | None]:
        self.begin_use(use, module=module)
        try:
            yield module if module is not None else self.get_module(use.component_name)
        finally:
            self.end_use(use, module=module)

    def ensure_ready(self, use: ComponentUse, module: nn.Module | None = None) -> None:
        """Prepare a shared component and wait without making it the active use."""
        resolved_module = (
            module if module is not None else self.get_module(use.component_name)
        )
        if resolved_module is None:
            return
        previous_shared = self._stage_shared_uses.get(use.component_name)
        already_shared = (
            previous_shared is not None
            and self._same_use(previous_shared, use)
            and previous_shared.target_dtype == use.target_dtype
            and self._modules_seen.get(use.component_name) is resolved_module
        )
        if self._track_warmup_memory and not already_shared:
            self._begin_warmup_transition(self._active_use, use)
        prepared = self._prepare_forward_use(use, module=resolved_module)
        if prepared is None:
            return
        self._stage_shared_uses[use.component_name] = use
        if self._track_warmup_memory and not already_shared:
            if self._active_use is not None:
                self._begin_warmup_use(self._active_use)
            else:
                self._begin_warmup_between_uses()

    def finish_unused_component(
        self, use: ComponentUse, module: nn.Module | None = None
    ) -> None:
        """Release retained weights when conditioning reuse skips their use."""
        if self._active_use is not None and self._same_use(self._active_use, use):
            return
        self._stage_shared_uses.pop(use.component_name, None)
        self._finish_use(use, module=module, keep_on_warmup=False, force=True)

    def remove_nvtx_hooks_for_module(self, module: nn.Module | None) -> None:
        """Detach NVTX hooks before a component object is deleted or replaced."""
        if module is None:
            return
        module_id = id(module)
        for key, (registered_id, hooks) in list(self._nvtx_hooks_by_use_key.items()):
            if registered_id != module_id:
                continue
            if self._active_nvtx_key == key:
                hooks.set_enabled(False)
                self._active_nvtx_key = None
            hooks.remove_hooks()
            del self._nvtx_hooks_by_use_key[key]

    def forget_module(self, module: nn.Module | None) -> None:
        """Drop manager-owned references before a component is deleted."""
        if module is None:
            return
        self.remove_nvtx_hooks_for_module(module)
        forgotten_component_names: set[str] = set()
        if self._active_use_module is module:
            forgotten_component_names.add(self._active_use.component_name)
            self._active_use = None
            self._active_use_module = None
            self.state.current_use = None
        for component_name, (cached_module, _) in list(self._strategy_cache.items()):
            if cached_module is module:
                del self._strategy_cache[component_name]
                forgotten_component_names.add(component_name)
        for component_name, seen_module in list(self._modules_seen.items()):
            if seen_module is module:
                del self._modules_seen[component_name]
                forgotten_component_names.add(component_name)
        for component_name in forgotten_component_names:
            self._uses_seen.pop(component_name, None)
            self._stage_shared_uses.pop(component_name, None)
        self._prefetched_use_keys = {
            key
            for key in self._prefetched_use_keys
            if key[1] not in forgotten_component_names
        }

    def finish_active_use(self, *, prefetch_next: bool = True) -> None:
        """Finish the currently active sequential use, if any."""
        if self._active_use is None:
            return
        active_use = self._active_use
        self._begin_warmup_transition(active_use, None)
        self._disable_active_nvtx()
        self._finish_use(
            active_use,
            module=self._active_use_module,
            keep_on_warmup=active_use.keep_ready_after_warmup,
        )
        self._active_use = None
        self._active_use_module = None
        self.state.current_use = None
        self._begin_warmup_between_uses()
        if prefetch_next:
            # Stages call this when done with their components, so a later use
            # declared by the same stage (e.g. transformer_2 on a warmup that
            # only ran the high-noise expert) will not run in this request.
            self._prefetch_next_memory_intensive_use(skip_stage=self.state.stage_name)

    def _prepare_forward_use(
        self, use: ComponentUse, module: nn.Module | None = None
    ) -> nn.Module | None:
        """Prepare a component that is about to run and wait until it is ready."""
        if module is None:
            module = self.get_module(use.component_name)
        if module is None:
            return None
        strategy = self.strategy_for(use.component_name, module)
        self._uses_seen[use.component_name] = use
        self._modules_seen[use.component_name] = module
        self.state.current_use = use
        strategy.prepare_for_use(module, use, self.state)
        strategy.wait_for_use(module, use, self.state)
        return module

    def _enable_nvtx_for_use(
        self, use: ComponentUse, module: nn.Module | None = None
    ) -> None:
        if (
            not self.server_args.enable_layerwise_nvtx_marker
            or self.state.batch_is_warmup
            or not isinstance(module, nn.Module)
        ):
            self._disable_active_nvtx()
            return

        key = self._use_key(use)
        if self._active_nvtx_key != key:
            self._disable_active_nvtx()

        module_id = id(module)
        existing = self._nvtx_hooks_by_use_key.get(key)
        if existing is None or existing[0] != module_id:
            if existing is not None:
                existing[1].remove_hooks()
                self._nvtx_hooks_by_use_key.pop(key, None)
            hooks = DiffusionNvtxHooks()
            prefix = self._nvtx_prefix_for_use(use)
            total = hooks.register_hooks(module, prefix=prefix)
            if total == 0:
                return
            logger.debug(
                "[component_residency] Registered NVTX hooks for %s on %d submodules",
                prefix,
                total,
            )
            self._nvtx_hooks_by_use_key[key] = (module_id, hooks)
        else:
            hooks = existing[1]

        hooks.set_enabled(True)
        self._active_nvtx_key = key

    def _disable_active_nvtx(self) -> None:
        if self._active_nvtx_key is None:
            return
        existing = self._nvtx_hooks_by_use_key.get(self._active_nvtx_key)
        if existing is not None:
            existing[1].set_enabled(False)
        self._active_nvtx_key = None

    def _remove_nvtx_hooks(self) -> None:
        self._disable_active_nvtx()
        for _, hooks in self._nvtx_hooks_by_use_key.values():
            hooks.remove_hooks()
        self._nvtx_hooks_by_use_key.clear()

    @staticmethod
    def _nvtx_prefix_for_use(use: ComponentUse) -> str:
        parts = [use.stage_name, use.component_name]
        if use.phase is not None and use.phase != use.component_name:
            parts.append(use.phase)
        return ".".join(parts)

    def prefetch_offloaded_component(self, component_name: str) -> None:
        """Prefetch a request-selected future use alongside the active component."""
        if (
            not current_platform.is_cuda()
            or current_platform.device_shares_host_memory()
            or self.server_args.explicit_residency_mode(component_name)
            != COMPONENT_OFFLOAD
        ):
            return
        for use in self.state.future_uses:
            if use.component_name != component_name:
                continue
            try:
                self._prefetch_use(use, request_selected=True)
            except torch.OutOfMemoryError:
                # Memory can change after the fit check. Retry on demand once
                # the active component has been released.
                self._finish_use(use, keep_on_warmup=False, force=True)
            return

    def _prefetch_use(
        self,
        use: ComponentUse,
        *,
        request_tail: bool = False,
        request_selected: bool = False,
    ) -> None:
        """Prepare a future memory-intensive component without waiting."""
        if not use.allow_prefetch and not request_selected:
            return
        if self._use_key(use) in self._prefetched_use_keys:
            return
        module = self.get_module(use.component_name)
        if module is None:
            return
        strategy = self.strategy_for(use.component_name, module)
        if request_selected:
            if not isinstance(strategy, ComponentOffloadStrategy):
                return
            if not prefetch_fits_device_memory(module, use, concurrent=True):
                return
        elif (
            isinstance(strategy, ComponentOffloadStrategy)
            and self._active_use is not None
        ):
            return
        # Resident layerwise already keeps a layer window on GPU. Only Flux3's
        # request-tail prefetch opts back in.
        if is_resident_layerwise_module(module) and not use.prefetch_after_request:
            return
        self._uses_seen[use.component_name] = use
        self._modules_seen[use.component_name] = module
        self._begin_warmup_prefetch(use, request_tail=request_tail)
        if strategy.prefetch_for_use(module, use, self.state):
            self._prefetched_use_keys.add(self._use_key(use))
        else:
            if self._track_warmup_memory:
                used_uses = (
                    () if request_tail else self._stage_used_uses(self._active_use)
                )
                self._warmup_phase_layout = WarmupPhasePeak(
                    active_components=self._warmup_active_components(used_uses),
                    allocated_bytes=0,
                    used_components=_sorted_names(
                        used.component_name for used in used_uses
                    ),
                )
            if not request_tail:
                self._begin_warmup_between_uses()

    def _finish_use(
        self,
        use: ComponentUse,
        *,
        module: nn.Module | None = None,
        keep_on_warmup: bool,
        force: bool = False,
    ) -> None:
        if module is None:
            module = self._modules_seen.get(use.component_name)
        if module is None:
            module = self.get_module(use.component_name)
        if module is None:
            return
        if not force:
            should_keep = (
                keep_on_warmup
                and self.state.batch_is_warmup
                and self.server_args.explicit_residency_mode(use.component_name) is None
            ) or self._should_keep_after_use(use)
            if should_keep:
                return
        strategy = self.strategy_for(use.component_name, module)
        was_on_supported_device = self._module_on_supported_device(module)
        strategy.finish_use(module, use, self.state)
        self._prefetched_use_keys = {
            key for key in self._prefetched_use_keys if key[1] != use.component_name
        }
        self._empty_cache_after_large_release(
            use, strategy, module, was_on_supported_device
        )

    def finish_request(self) -> None:
        self.finish_active_use(prefetch_next=False)
        self._stage_shared_uses.clear()
        preferred_uses = self._preferred_request_end_uses()
        try:
            for component_name, use in list(self._uses_seen.items()):
                module = self._modules_seen.get(component_name)
                if module is None:
                    module = self.get_module(component_name)
                if module is None:
                    continue
                # pipeline hints must not override an explicit placement policy
                explicit_mode = self.server_args.explicit_residency_mode(component_name)
                preferred = component_name in preferred_uses and explicit_mode is None
                if (
                    self.state.batch_is_warmup
                    and use.keep_ready_after_warmup
                    and explicit_mode is None
                ):
                    continue
                if use.keep_ready_after_request:
                    continue
                if is_resident_layerwise_module(module):
                    preferred = False
                keep_single_dit = self._should_keep_single_dit(component_name, module)
                if not preferred and keep_single_dit:
                    continue
                preferred = preferred and (
                    not self._is_single_dit_component(component_name) or keep_single_dit
                )
                strategy = self.strategy_for(component_name, module)
                will_prepare = self.state.batch_is_warmup and preferred
                if self._track_warmup_memory:
                    self._begin_warmup_phase(f"request:cleanup:{component_name}")
                was_on_supported_device = self._module_on_supported_device(module)
                prepared = strategy.finish_request(
                    module, use, self.state, preferred=preferred
                )
                # every strategy reports what it left on the device, so a
                # preload that was skipped or rolled back holds nothing
                if self._track_warmup_memory and will_prepare and prepared:
                    self._warmup_phase_layout = WarmupPhasePeak(
                        active_components=self._warmup_active_components((use,)),
                        allocated_bytes=0,
                        used_components=_sorted_names((component_name,)),
                    )
                self._empty_cache_after_large_release(
                    use, strategy, module, was_on_supported_device
                )
            if (
                current_platform.device_shares_host_memory()
                and torch.get_device_module().is_available()
            ):
                # One pool: every byte the caching allocator keeps reserved between
                # requests is page cache the next request's streamed encoder cannot use.
                torch.get_device_module().empty_cache()
                if envs.SGLANG_DIFFUSION_DEBUG_HOST_MEMORY:
                    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.breakdown import (
                        log_host_memory_breakdown,
                    )

                    self._debug_requests_seen += 1
                    log_host_memory_breakdown(
                        self.pipeline.modules,
                        label=f"after request {self._debug_requests_seen}",
                    )
            self._prefetch_next_request()
            if self._track_warmup_memory:
                self._record_warmup_phase_peak()
                device_module = torch.get_device_module()
                self._warmup_phase_peaks["idle"] = WarmupPhasePeak(
                    self._warmup_active_components(),
                    int(device_module.memory_allocated()),
                    reserved_bytes=int(device_module.memory_reserved()),
                )
        except Exception:
            # the phase that ran out of memory never reached its own boundary,
            # and it is the phase the planner most needs to see
            if self._track_warmup_memory:
                self._record_warmup_phase_peak()
            raise
        finally:
            if self._track_warmup_memory:
                self._completed_warmup_phase_peaks = dict(self._warmup_phase_peaks)
            self._track_warmup_memory = False

    def _prefetch_next_request(self) -> None:
        """H2D / restore uses that set prefetch_after_request."""
        for uses in self._stage_uses_by_index:
            for use in uses:
                if not use.prefetch_after_request:
                    continue
                if use.keep_ready_after_request:
                    continue
                self._prefetch_use(use, request_tail=True)
                logger.info(
                    "prefetch %s for the next request",
                    use.component_name,
                )

    def _warmup_active_components(
        self, active_uses: Sequence[ComponentUse] = ()
    ) -> tuple[str, ...]:
        # dormant layerwise modules hold only their resident window
        components = {use.component_name for use in active_uses}
        for component_name, module in self.pipeline.modules.items():
            if not isinstance(module, nn.Module):
                continue
            if is_layerwise_offloaded_module(module):
                continue
            if self._module_on_supported_device(module):
                components.add(component_name)
        return tuple(sorted(components))

    def _begin_warmup_phase(
        self,
        key: str,
        *,
        used_uses: Sequence[ComponentUse] = (),
        prefetched_uses: Sequence[ComponentUse] = (),
        full_weight_transition_components: tuple[str, ...] = (),
    ) -> None:
        if not self._track_warmup_memory:
            return
        # a phase entered again keeps its own layout instead of merging
        occurrence = self._warmup_phase_occurrences.get(key, 0)
        self._warmup_phase_occurrences[key] = occurrence + 1
        if occurrence:
            key = f"{key}:occurrence:{occurrence}"
        layout = WarmupPhasePeak(
            active_components=self._warmup_active_components(
                (*used_uses, *prefetched_uses)
            ),
            allocated_bytes=0,
            used_components=_sorted_names(use.component_name for use in used_uses),
            prefetched_components=_sorted_names(
                use.component_name for use in prefetched_uses
            ),
            full_weight_transition_components=full_weight_transition_components,
        )
        self._enter_warmup_phase(key, layout)

    def _enter_warmup_phase(self, key: str, layout: WarmupPhasePeak) -> None:
        self._record_warmup_phase_peak()
        self._warmup_phase_key = key
        self._warmup_phase_layout = layout
        torch.get_device_module().reset_peak_memory_stats()

    def _stage_used_uses(self, *uses: ComponentUse | None) -> tuple[ComponentUse, ...]:
        combined: list[ComponentUse] = list(self._stage_shared_uses.values())
        combined.extend(use for use in uses if use is not None)
        return tuple(combined)

    def _begin_warmup_transition(
        self, previous: ComponentUse | None, upcoming: ComponentUse | None
    ) -> None:
        if not self._track_warmup_memory:
            return
        previous_name = previous.component_name if previous is not None else "idle"
        upcoming_name = upcoming.component_name if upcoming is not None else "idle"
        self._begin_warmup_phase(
            f"{self.state.stage_index}:{self.state.stage_name}:transition:"
            f"{previous_name}->{upcoming_name}",
            used_uses=self._stage_used_uses(previous, upcoming),
        )

    def _begin_warmup_use(self, use: ComponentUse) -> None:
        if not self._track_warmup_memory:
            return
        phase = use.phase or use.component_name
        self._begin_warmup_phase(
            f"{self.state.stage_index}:{self.state.stage_name}:use:{phase}",
            used_uses=self._stage_used_uses(use),
        )

    def _begin_warmup_between_uses(self) -> None:
        if not self._track_warmup_memory:
            return
        self._begin_warmup_phase(
            f"{self.state.stage_index}:{self.state.stage_name}:between",
            used_uses=self._stage_used_uses(),
        )

    def _begin_warmup_prefetch(
        self, use: ComponentUse, *, request_tail: bool = False
    ) -> None:
        if not self._track_warmup_memory:
            return
        phase = use.phase or use.component_name
        key = (
            f"request:prefetch:{phase}"
            if request_tail
            else f"{self.state.stage_index}:{self.state.stage_name}:prefetch:{phase}"
        )
        self._begin_warmup_phase(
            key,
            used_uses=() if request_tail else self._stage_used_uses(self._active_use),
            prefetched_uses=(use,),
        )

    def _record_warmup_phase_peak(self) -> None:
        if not self._track_warmup_memory or self._warmup_phase_key is None:
            return
        device_module = torch.get_device_module()
        peak = msgspec.structs.replace(
            self._warmup_phase_layout,
            allocated_bytes=int(device_module.max_memory_allocated()),
            reserved_bytes=int(device_module.max_memory_reserved()),
        )
        previous = self._warmup_phase_peaks.get(self._warmup_phase_key)
        self._warmup_phase_peaks[self._warmup_phase_key] = (
            peak if previous is None else previous.merged(peak)
        )

    def take_warmup_phase_peaks(self) -> dict[str, WarmupPhasePeak]:
        """Return and clear the most recently completed warmup phase peaks."""
        peaks = self._completed_warmup_phase_peaks
        self._completed_warmup_phase_peaks = {}
        return peaks

    def current_device_components(self) -> tuple[str, ...]:
        """Components whose complete module is on the device now."""
        return self._warmup_active_components()

    def stage_name(self, stage: ComponentResidencyStage) -> str:
        return self._stage_names_by_id.get(id(stage), stage.__class__.__name__)

    def component_name_for_module(self, module: nn.Module | None, default: str) -> str:
        if module is None:
            return default
        for name, candidate in self.pipeline.modules.items():
            if candidate is module:
                return name
        return default

    def get_module(self, component_name: str) -> nn.Module | None:
        module = self.pipeline.modules.get(component_name)
        return module if isinstance(module, nn.Module) else None

    def strategy_for(
        self, component_name: str, module: nn.Module
    ) -> ComponentResidencyStrategy:
        cached = self._strategy_cache.get(component_name)
        if cached is not None and cached[0] is module:
            return cached[1]
        custom_strategy = self._custom_strategies.get(component_name)
        if custom_strategy is None:
            strategy = build_component_residency_strategy(
                component_name,
                module,
                self.server_args,
                pin_budget=(
                    self.host_pin_budget
                    if self.server_args.residency_mode(component_name)
                    == SNAPSHOT_OFFLOAD
                    and self.server_args.pin_cpu_memory
                    else None
                ),
                keep_load_dtype=self._uses_disagree_on_dtype(component_name),
            )
        else:
            strategy = custom_strategy
        self._strategy_cache[component_name] = (module, strategy)
        return strategy

    def _next_stage_name(self, stage_index: int) -> str | None:
        next_index = stage_index + 1
        if next_index < 0 or next_index >= len(self.state.stages):
            return None
        return self.stage_name(self.state.stages[next_index])

    def _mark_current_use(self, use: ComponentUse) -> None:
        index = self._locate_use_index(use)
        if index is None:
            self._current_use_index = len(self._ordered_uses)
            self.state.future_uses = ()
            return
        self._current_use_index = index
        self.state.future_uses = self._ordered_uses[index + 1 :]

    def _locate_use_index(self, use: ComponentUse) -> int | None:
        for index in range(self._current_use_index + 1, len(self._ordered_uses)):
            if self._same_use(self._ordered_uses[index], use):
                return index
        return None

    def _prefetch_next_memory_intensive_use(
        self, *, skip_stage: str | None = None
    ) -> None:
        for use in self._ordered_uses[self._current_use_index + 1 :]:
            if not use.memory_intensive or use.stage_name == skip_stage:
                continue
            if self._use_key(use) in self._prefetched_use_keys:
                return
            self._prefetch_use(use)
            return

    def _release_unconsumed_stage_prefetches(self) -> None:
        """Release prefetched uses of the ending stage that never began."""
        for use in self.state.future_uses:
            key = self._use_key(use)
            if use.stage_name != self.state.stage_name or (
                key not in self._prefetched_use_keys
            ):
                continue
            self._prefetched_use_keys.discard(key)
            if self._active_use is None or (
                self._active_use.component_name != use.component_name
            ):
                self._finish_use(use, keep_on_warmup=False, force=True)

    def _should_keep_after_use(self, use: ComponentUse) -> bool:
        if use.keep_ready_after_request:
            return True
        if self.state.future_uses and self._same_use(use, self.state.future_uses[0]):
            return True
        if use.release_after_use:
            return False
        module = self.get_module(use.component_name)
        if module is not None and self._should_keep_single_dit(
            use.component_name, module
        ):
            if is_resident_layerwise_module(module):
                # Layerwise DiT with resident layers must not stay on GPU through decode.
                return False
            return True
        return False

    def _should_keep_single_dit(self, component_name: str, module: nn.Module) -> bool:
        if not self._is_single_dit_component(component_name):
            return False
        return isinstance(self.strategy_for(component_name, module), ResidentStrategy)

    def _is_single_dit_component(self, component_name: str) -> bool:
        modules = self.pipeline.modules
        return (component_name == "transformer" and "transformer_2" not in modules) or (
            component_name == "video_dit" and "video_dit_2" not in modules
        )

    def _preferred_request_end_use(self) -> ComponentUse | None:
        for uses in self._stage_uses_by_index:
            for use in uses:
                if use.preferred_ready_after_request:
                    return use
        for uses in self._stage_uses_by_index:
            if uses:
                return uses[0]
        return None

    def _preferred_request_end_uses(self) -> dict[str, ComponentUse]:
        preferred_uses: dict[str, ComponentUse] = {}
        for uses in self._stage_uses_by_index:
            for use in uses:
                if use.preferred_ready_after_request:
                    preferred_uses[use.component_name] = use
        for use in self._uses_seen.values():
            if use.preferred_ready_after_request:
                preferred_uses[use.component_name] = use
        if preferred_uses:
            return preferred_uses
        preferred_use = self._preferred_request_end_use()
        if preferred_use is None:
            return {}
        return {preferred_use.component_name: preferred_use}

    @staticmethod
    def _same_use(lhs: ComponentUse, rhs: ComponentUse) -> bool:
        return lhs.component_name == rhs.component_name and lhs.phase == rhs.phase

    @staticmethod
    def _use_key(use: ComponentUse) -> tuple[str, str, str | None]:
        return (use.stage_name, use.component_name, use.phase)

    def _module_device(self, module: nn.Module | None) -> str | None:
        if module is None:
            return None
        param = next(module.parameters(), None)
        if param is not None:
            return param.device.type
        buffer = next(module.buffers(), None)
        return buffer.device.type if buffer is not None else None

    def _module_on_supported_device(self, module: nn.Module | None) -> bool:
        is_supported_platform = (
            current_platform.is_cuda()
            or current_platform.is_rocm()
            or current_platform.is_npu()
            or current_platform.is_xpu()
        )
        return is_supported_platform and current_platform.is_device_type(
            self._module_device(module)
        )

    def _module_on_cuda(self, module: nn.Module | None) -> bool:
        """True if any parameter or buffer still has CUDA storage."""
        if module is None:
            return False
        for tensor in module.parameters():
            if tensor.device.type == "cuda":
                return True
        for tensor in module.buffers():
            if tensor.device.type == "cuda":
                return True
        return False

    def _empty_cache_after_large_release(
        self,
        use: ComponentUse,
        strategy: ComponentResidencyStrategy,
        module: nn.Module,
        was_on_supported_device: bool,
    ) -> None:
        if not use.memory_intensive:
            return
        if use.skip_empty_cache_on_release:
            return
        if self._keep_ready_component_on_cuda():
            return
        released_device_storage = (
            was_on_supported_device and not self._module_on_supported_device(module)
        )
        released_layerwise_storage = isinstance(strategy, LayerwiseOffloadStrategy)
        should_empty_component_cache = (
            released_device_storage and not current_platform.is_npu()
        )
        if not (should_empty_component_cache or released_layerwise_storage):
            return
        if not torch.get_device_module().is_available():
            return
        torch.get_device_module().empty_cache()

    def _keep_ready_component_on_cuda(self) -> bool:
        """True if a keep-ready component still owns CUDA storage."""
        for component_name, seen_use in self._uses_seen.items():
            if not seen_use.keep_ready_after_request:
                continue
            seen = self._modules_seen.get(component_name)
            if seen is None:
                seen = self.get_module(component_name)
            if self._module_on_cuda(seen):
                return True
        return False


_GLOBAL_COMPONENT_RESIDENCY_MANAGER: ComponentResidencyManager | None = None


def peek_global_component_residency_manager() -> ComponentResidencyManager | None:
    """Return the process-global manager without creating one."""
    return _GLOBAL_COMPONENT_RESIDENCY_MANAGER


def get_global_component_residency_manager(
    pipeline: ComponentResidencyPipeline,
    server_args: ServerArgs,
) -> ComponentResidencyManager:
    global _GLOBAL_COMPONENT_RESIDENCY_MANAGER

    if _GLOBAL_COMPONENT_RESIDENCY_MANAGER is None:
        _GLOBAL_COMPONENT_RESIDENCY_MANAGER = ComponentResidencyManager(
            pipeline, server_args
        )
    else:
        _GLOBAL_COMPONENT_RESIDENCY_MANAGER.refresh_server_args(server_args)
    _GLOBAL_COMPONENT_RESIDENCY_MANAGER.refresh_pipeline(pipeline)

    return _GLOBAL_COMPONENT_RESIDENCY_MANAGER
