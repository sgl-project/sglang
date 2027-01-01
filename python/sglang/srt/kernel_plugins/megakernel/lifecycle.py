# SPDX-License-Identifier: Apache-2.0
"""Megakernel worker hooks, TP coordination and provider lifecycle."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Generic, TypeVar

import msgspec
import torch.distributed as dist

from sglang.kernels.plugin_kernels.megakernel.spec import (
    MEGAKERNEL_API_VERSION,
    BuildContext,
    BuiltMegakernel,
    MegakernelSpec,
    PlatformPreparationView,
    SupportsStateSlotReset,
    find_spec_with_path,
    find_target_registration,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.kernel_plugins.forward_provider import (
    ForwardBuild,
    ForwardSelection,
    installed_forward,
)
from sglang.srt.kernel_plugins.megakernel.validation import (
    deadline_s,
    megakernel_config_disable_reasons,
    requirement_reasons,
)
from sglang.srt.plugins import model_forward
from sglang.srt.plugins.hook_registry import HookRegistry, HookSource
from sglang.srt.runtime_context import get_context, get_device, get_exec, get_parallel

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs


class MegakernelSelection(msgspec.Struct, frozen=True):
    """Provider identity carried by the resolved launch to child processes."""

    architecture: str
    target: str
    path: str
    api_version: int
    # PlatformBinding selects an exact registration before importing its spec.
    # ForwardBinding resolves the spec, including architecture defaults, at launch.
    name: str | None = None
    allow_default: bool = False
    # Unknown until a lazy registration is validated. A known False avoids
    # importing the provider in tokenizer processes that need no callback.
    has_request_validator: bool | None = None

    @property
    def identity(self) -> tuple[str, str | None, int]:
        """Ranks can use different device targets if they resolve the same provider."""
        return self.path, self.name, self.api_version


def get_megakernel_selection(
    server_args: ServerArgs,
) -> MegakernelSelection | ForwardSelection | None:
    return getattr(server_args, "_megakernel_selection", None)


class ProviderBinding(ABC):
    """Integration selected by the active platform. Instances hold no per-model state."""

    def select(self, server_args: ServerArgs) -> None:
        """Optionally select a provider before final argument resolution."""

    def resolve(self, server_args: ServerArgs) -> None:
        """Apply provider defaults once graph and speculative settings are resolved."""

    def validate(self, server_args: ServerArgs) -> None:
        """Validate final launch settings."""

    @abstractmethod
    def install_hooks(self, server_args: ServerArgs, *, gpu_id: int) -> None:
        """Apply provider hooks before worker construction."""

    @abstractmethod
    def plan(self, model_runner: ModelRunner) -> MegakernelBuild | ForwardBuild | None:
        """Validate this worker and describe how to build and stage dispatch."""


def model_forward_enabled() -> bool:
    """Whether this process runs a model forward backend."""
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().kernel.model_forward_backend is not None
    )


def active_flag() -> str:
    return (
        "--model-forward-backend" if model_forward_enabled() else "--enable-megakernel"
    )


def _provider_binding(server_args: ServerArgs) -> ProviderBinding | None:
    from sglang.srt.platforms import current_platform

    if isinstance(get_megakernel_selection(server_args), ForwardSelection):
        return ModelForwardBinding()
    cfg = resolving_view(server_args)
    backend = getattr(cfg, "model_forward_backend", None)
    if backend is not None:
        if backend != "mono":
            raise ValueError(f"--model-forward-backend: unknown backend {backend!r}")
        if not current_platform.is_rocm() or cfg.enable_megakernel or cfg.use_ray:
            raise ValueError(
                "--model-forward-backend requires ROCm without --enable-megakernel or --use-ray"
            )
    elif not getattr(cfg, "enable_megakernel", False):
        return None
    return current_platform.get_megakernel_binding(server_args)


def select_megakernel(server_args: ServerArgs) -> None:
    if resolving_view(server_args).model_forward_provider is not None:
        ModelForwardBinding().select(server_args)
        return
    binding = _provider_binding(server_args)
    if binding is not None:
        binding.select(server_args)


def resolve_megakernel(server_args: ServerArgs) -> None:
    binding = _provider_binding(server_args)
    if binding is not None:
        binding.resolve(server_args)


def validate_megakernel(server_args: ServerArgs) -> None:
    binding = _provider_binding(server_args)
    if binding is not None:
        binding.validate(server_args)


def install_megakernel_hooks(server_args: ServerArgs, *, gpu_id: int) -> None:
    binding = _provider_binding(server_args)
    if binding is not None:
        binding.install_hooks(server_args, gpu_id=gpu_id)


class PlatformBinding(ProviderBinding):
    """Whole-step delegate with exact device targeting and platform-owned pools."""

    flag = "--enable-megakernel"

    def select(self, server_args: ServerArgs) -> None:
        from sglang.srt.platforms import current_platform

        cfg = resolving_view(server_args)
        target = current_platform.get_megakernel_target()
        if not isinstance(target, str) or not target:
            raise ValueError(
                f"{current_platform.device_name} advertises megakernel support but "
                "did not provide a device target"
            )
        hf_config = model_config_of(server_args).hf_config
        registration = find_target_registration(hf_config.architectures, target=target)
        if registration is None:
            raise ValueError(
                f"{self.flag}: no provider is registered for "
                f"{hf_config.architectures} on {target}"
            )

        architecture, path = registration
        for name in ("enable_amd_monokernel", "enable_xpu_monokernel"):
            if getattr(cfg, name, False):
                raise ValueError(
                    f"{self.flag} cannot be used with --{name.replace('_', '-')}"
                )
        server_args._megakernel_selection = MegakernelSelection(
            architecture, target, path, MEGAKERNEL_API_VERSION
        )

    def validate(self, server_args: ServerArgs) -> None:
        """Validate the selected spec against the final resolved launch settings."""
        spec = load_selected_megakernel(server_args)
        if spec is None:
            return

        cfg = resolving_view(server_args)
        model_config = model_config_of(server_args)
        selection = get_megakernel_selection(server_args)
        if selection.architecture not in (model_config.hf_config.architectures or ()):
            raise ValueError(f"model architecture changed after selecting {selection}")
        reasons = megakernel_config_disable_reasons(
            spec=spec,
            cfg=cfg,
            hf_config=model_config.hf_config,
            model_config=model_config,
        )
        if reasons:
            raise ValueError(
                f"megakernel {spec.name} cannot serve this setup:\n  - "
                + "\n  - ".join(reasons)
            )

        server_args._megakernel_selection = msgspec.structs.replace(
            selection,
            name=spec.name,
            has_request_validator=spec.request_disable_reasons is not None,
        )

    def install_hooks(self, server_args, *, gpu_id):
        selection = get_megakernel_selection(server_args)
        spec = load_selected_megakernel(server_args)
        if spec is not None and spec.register_hooks is not None:
            apply_provider_hooks(
                spec, HookSource(plugin_name=selection.path, dist_name=None)
            )

    def plan(self, model_runner):
        if model_runner.is_draft_worker:
            return None
        selection = get_megakernel_selection(model_runner.server_args)
        if selection is None:
            raise ValueError("megakernel worker has no launch selection")
        return _platform_build(model_runner, selection)


class ModelForwardBinding(PlatformBinding):
    """Use the platform's target without requiring its megakernel binding."""

    def select(self, server_args: ServerArgs) -> None:
        from sglang.srt.platforms import current_platform

        cfg = resolving_view(server_args)
        if (
            cfg.enable_megakernel
            or getattr(cfg, "model_forward_backend", None) is not None
            or cfg.enable_amd_monokernel
            or cfg.enable_xpu_monokernel
        ):
            raise ValueError(
                "--model-forward-provider cannot be combined with --model-forward-backend, a megakernel or monokernel"
            )
        target = current_platform.get_model_forward_target(cfg.base_gpu_id)
        name = cfg.model_forward_provider
        hf_config = model_config_of(server_args).hf_config
        architecture, path = model_forward.resolve_registration(
            name=name, architectures=hf_config.architectures, target=target
        )
        server_args._megakernel_selection = ForwardSelection(
            name, architecture, target, path, model_forward.MODEL_FORWARD_API_VERSION
        )


def load_selected_megakernel(
    server_args: ServerArgs,
) -> MegakernelSpec | model_forward.ModelForwardSpec | None:
    """Resolve the selected provider against this process's existing registry."""
    selection = get_megakernel_selection(server_args)
    if selection is None:
        return None

    if isinstance(selection, ForwardSelection):
        if selection.api_version != model_forward.MODEL_FORWARD_API_VERSION:
            raise ValueError("Forward provider API differs from the launcher's version")
        return model_forward.load_spec(
            name=selection.name,
            architecture=selection.architecture,
            target=selection.target,
            path=selection.path,
        )

    if not selection.allow_default:
        # Check an exact platform registration before importing its module.
        from sglang.srt.platforms import current_platform

        if not (
            current_platform.capabilities.supports_megakernel
            and current_platform.get_megakernel_target() == selection.target
        ):
            raise ValueError(
                f"this process cannot serve the selected megakernel {selection}"
            )

        registration = find_target_registration(
            [selection.architecture], target=selection.target
        )
        if registration != (selection.architecture, selection.path):
            raise ValueError(
                f"this process has megakernel registration {registration!r}; "
                f"the launcher selected {selection.path!r} for "
                f"{selection.architecture} on {selection.target}"
            )
    spec, path, reason = find_spec_with_path(
        architectures=[selection.architecture],
        isa=selection.target,
        allow_default=selection.allow_default,
    )
    if spec is None:
        raise ValueError(f"cannot load the selected megakernel: {reason}")
    if path != selection.path or (
        selection.name is not None and spec.name != selection.name
    ):
        raise ValueError(
            f"this process selected {path!r} ({spec.name}); the launcher selected {selection!r}"
        )
    if spec.api_version != selection.api_version:
        raise ValueError(
            f"megakernel {selection.path!r} uses API {spec.api_version}; "
            f"the launcher selected API {selection.api_version}"
        )
    return spec


def make_megakernel_request_validator(
    server_args: ServerArgs,
) -> Callable[[Any], None] | None:
    """Resolve the frontend checker once, using the launcher's selected spec."""
    selection = get_megakernel_selection(server_args)
    if selection is None or selection.has_request_validator is False:
        return None
    spec = load_selected_megakernel(server_args)
    check = spec.request_disable_reasons
    if check is None:
        if selection.has_request_validator:
            raise ValueError(f"{spec.name} lost its launch-time request validator")
        return None

    def validate(request: Any) -> None:
        reasons = check(request)
        if reasons:
            raise ValueError(
                f"{spec.name} cannot serve this request:\n  - " + "\n  - ".join(reasons)
            )

    return validate


def apply_provider_hooks(
    spec: MegakernelSpec | model_forward.ModelForwardSpec, source: HookSource
) -> None:
    """Refuse a target that was already patched or that could not be patched."""

    def refuse(reasons: list[str]) -> None:
        if reasons:
            raise ValueError(f"Cannot install {spec.name} hooks: " + "; ".join(reasons))

    before = HookRegistry.hook_counts()
    with HookRegistry.registering_as(source):
        spec.register_hooks()
    targets = sorted(
        target
        for target, count in HookRegistry.hook_counts().items()
        if count > before.get(target, 0)
    )
    # apply_hooks() skips a patched target and only logs one it fails to patch
    refuse(
        [
            f"{target} was patched at plugin load, before {spec.name} hooked it"
            for target in targets
            if target in HookRegistry.applied_targets()
        ]
    )
    HookRegistry.apply_hooks()
    applied = HookRegistry.applied_targets()
    refuse(
        [
            f"{spec.name}'s hooks on {target} did not apply; see 'Failed to apply "
            "hooks' above"
            for target in targets
            if target not in applied
        ]
    )
    logger.info(
        "Megakernel: %s hooks %d targets before the model is built",
        spec.name,
        len(targets),
    )


@dataclass(kw_only=True)
class InstalledMegakernel:
    """Resources owned by a model, published only after TP agreement."""

    built: BuiltMegakernel
    prepare: Callable | None
    binding: Any
    # Only whole-step delegates take over eager input staging. Other bindings
    # wrap the model forward so eager and captured execution share that wrapper.
    dispatch: Callable | None = None
    pool_layout: Any = None
    mlp_sync_cohort_metadata: bool = False
    entries_only: bool = False

    def agreement(self) -> dict[str, Any]:
        return {}

    def prepare_resources(self, runner: ModelRunner) -> None:
        raise NotImplementedError


@dataclass(kw_only=True)
class _PlatformMegakernel(InstalledMegakernel):
    selection: MegakernelSelection
    prepared: bool = False

    def agreement(self):
        return {
            "selection": self.selection,
            "pool layout": (
                type(self.pool_layout).__module__,
                type(self.pool_layout).__qualname__,
            ),
        }

    def prepare_resources(self, runner):
        if self.prepared:
            return
        if self.prepare is not None:

            def prepare_provider():
                view = PlatformPreparationView(
                    token_to_kv_pool=runner.token_to_kv_pool,
                    req_to_token_pool=runner.req_to_token_pool,
                    attn_backend=runner.attn_backend,
                )
                self.prepare(self.built, view)

            _local_phase("provider preparation", prepare_provider)
        prepare = getattr(self.dispatch, "prepare", None)
        if prepare is not None:
            prepare(runner)
        self.prepared = True


def installed_megakernel(model) -> InstalledMegakernel | None:
    return None if model is None else model.__dict__.get("_megakernel")


def built_megakernel(model) -> BuiltMegakernel | None:
    """The object built by the installed provider, regardless of dispatch strategy."""
    installed = installed_megakernel(model)
    return None if installed is None else installed.built


def megakernel_state(model) -> SupportsStateSlotReset | None:
    built = built_megakernel(model)
    if isinstance(built, SupportsStateSlotReset):
        return built
    return None


def prepare_megakernel(model_runner: ModelRunner) -> None:
    """Prepare the same installation used for pool sizing and dispatch."""
    installed = installed_megakernel(model_runner.model)
    if installed is not None:
        installed.prepare_resources(model_runner)


def megakernel_dispatch(model) -> Callable | None:
    """The whole-step delegate, or None when the runner calls model.forward."""
    installed = installed_megakernel(model)
    return None if installed is None else installed.dispatch


def prepare_forward_provider(model_runner: ModelRunner) -> None:
    """Platform runners can start capturing without running CUDA warmup."""
    installed = installed_forward(model_runner.model)
    if installed is not None:
        _local_phase("forward preparation", lambda: installed.prepare(model_runner))
    elif megakernel_dispatch(model_runner.model) is not None:
        prepare_megakernel(model_runner)


def megakernel_pool_layout(model) -> Any:
    installed = installed_forward(model) or installed_megakernel(model)
    return None if installed is None else installed.pool_layout


def megakernel_needs_mlp_sync_cohort(model) -> bool:
    installed = installed_forward(model) or installed_megakernel(model)
    return installed is not None and installed.mlp_sync_cohort_metadata


def _gather_tp(obj: Any, group: Any = None) -> list[Any]:
    """Gather a value from every rank of group (default: TP) through its CPU group."""
    group = get_parallel().tp_group if group is None else group
    if group.world_size == 1:
        return [obj]
    out: list[Any] = [None] * group.world_size
    dist.all_gather_object(out, obj, group=group.cpu_group)
    return out


_T = TypeVar("_T")


def _local_phase(name: str, run: Callable[[], _T]) -> _T:
    """Report rank-local failures before peers enter another bootstrap phase."""
    try:
        result = run()
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    else:
        local_error = None
    errors = [
        f"rank {rank}: {error}"
        for rank, error in enumerate(_gather_tp(local_error))
        if error is not None
    ]
    if errors:
        raise ValueError(f"megakernel {name} failed: " + "; ".join(errors))
    return result


_Installation = TypeVar("_Installation", bound=InstalledMegakernel)


@dataclass(frozen=True, kw_only=True)
class MegakernelBuild(Generic[_Installation]):
    """Worker preflight result. Dispatch is staged only after TP build agreement."""

    spec: MegakernelSpec
    context: BuildContext
    bind: Callable[[BuiltMegakernel], _Installation]
    stage_dispatch: Callable[[_Installation], Callable[[], None] | None]
    build_override: Callable[[], BuiltMegakernel] | None = None


def install_megakernel(model_runner: ModelRunner) -> None:
    """Install the selected provider after weight transforms and before KV sizing."""
    binding = _provider_binding(model_runner.server_args)
    if binding is None:
        return
    plan = binding.plan(model_runner)
    if plan is None:
        return

    model = model_runner.model
    hf_config = model_runner.model_config.hf_config
    spec, context = plan.spec, plan.context

    def build():
        if isinstance(plan, ForwardBuild):
            return plan.build(model_runner)
        built = (
            spec.build(model, hf_config, context)
            if plan.build_override is None
            else plan.build_override()
        )
        widths = tuple(built.widths)
        installed = plan.bind(built)
        installed.mlp_sync_cohort_metadata = spec.mlp_sync_cohort_metadata
        if spec.max_rows > 0 and not widths and not installed.entries_only:
            raise ValueError(f"{spec.name} built no widths from {context.widths}")
        signature = {
            "provider": spec.name,
            "widths": widths,
            "preparation": spec.prepare is not None,
            "cohort": installed.mlp_sync_cohort_metadata,
            **installed.agreement(),
        }
        return installed, signature

    installed, signature = _local_phase("build", build)
    reports = _gather_tp(signature)
    if any(report != signature for report in reports):
        raise ValueError(
            f"ranks disagree on megakernel build for {spec.name}: {reports}"
        )
    if isinstance(plan, ForwardBuild):
        publish = _local_phase(
            "forward installation", lambda: plan.stage_dispatch(model, installed)
        )
        publish()
        model._derived_weight_cache_error = f"Online weight updates are not supported with --model-forward-provider {spec.name}"
        return
    publish = _local_phase(
        "dispatch installation", lambda: plan.stage_dispatch(installed)
    )
    if publish is not None:
        publish()
    # Keep plugin resources outside the module and state-dict trees.
    model.__dict__["_megakernel"] = installed
    model._derived_weight_cache_error = (
        f"Online weight updates are not supported with {active_flag()} ({spec.name})"
    )


def _platform_build(
    model_runner: ModelRunner, selection: MegakernelSelection | ForwardSelection
) -> MegakernelBuild[_PlatformMegakernel] | ForwardBuild:
    from sglang.srt.platforms import current_platform

    model = model_runner.model
    hf_config = model_runner.model_config.hf_config

    def preflight():
        spec = load_selected_megakernel(model_runner.server_args)
        assert spec is not None
        if selection.architecture not in (hf_config.architectures or ()):
            raise ValueError(f"loaded model does not match the selected {selection}")
        reasons = requirement_reasons(
            spec=spec,
            hf_config=hf_config,
            tp_size=get_parallel().tp_size,
            graph=get_exec().graph.cuda_graph_config,
        )
        if spec.model_disable_reasons is not None:
            reasons += spec.model_disable_reasons(model, hf_config)
        if reasons:
            raise ValueError("; ".join(reasons))
        tokens = model_runner.decode_num_tokens_per_req()
        if isinstance(selection, ForwardSelection):
            actual = current_platform.get_model_forward_target(model_runner.gpu_id)
            if actual != selection.target:
                raise ValueError(
                    f"worker target {actual} differs from selected {selection.target}"
                )
            return spec, model_forward.ForwardBuildContext(
                target=actual,
                tp_group=get_parallel().tp_group,
                tokens_per_request=tokens,
                deadline_s=deadline_s(get_device().watchdog_timeout),
            )
        return spec, BuildContext(
            widths=tuple(range(tokens, spec.max_rows + 1, tokens)),
            tokens_per_request=tokens,
            deadline_s=deadline_s(get_device().watchdog_timeout),
        )

    spec, context = _local_phase("model validation", preflight)

    if isinstance(selection, ForwardSelection):
        return ForwardBuild(spec, context, selection)

    def bind(built):
        layout = getattr(built, "pool_layout", None)
        if layout is not None:
            if model_runner.spec_algorithm.is_speculative():
                raise ValueError(
                    "a custom megakernel pool layout cannot share pools with a speculative draft"
                )
            current_platform.activate_megakernel_pool_layout(layout)
        return _PlatformMegakernel(
            built=built,
            binding=context.binding,
            pool_layout=layout,
            prepare=spec.prepare,
            selection=selection,
        )

    def stage_dispatch(installed):
        dispatch = current_platform.install_megakernel_dispatch(
            model=model, built=installed.built, binding=installed.binding
        )
        if not callable(dispatch):
            raise TypeError("the platform must return a whole-step megakernel callable")
        installed.dispatch = dispatch

    return MegakernelBuild(
        spec=spec,
        context=context,
        bind=bind,
        stage_dispatch=stage_dispatch,
    )
