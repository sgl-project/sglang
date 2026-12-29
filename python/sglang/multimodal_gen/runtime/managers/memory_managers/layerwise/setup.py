# SPDX-License-Identifier: Apache-2.0
"""Configure layerwise offload across pipeline components."""

from collections.abc import Mapping, Sequence

import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
    describe_host_memory,
    module_weight_bytes,
    pin_benefit_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    LAYERWISE_OFFLOAD_ALL_COMPONENTS,
    LAYERWISE_OFFLOAD_DIT_GROUP,
    is_dit_component_name,
    layerwise_component_matches_any_selection,
    normalize_layerwise_offload_components,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_RESIDENCY_GROUPS,
    LAYERWISE_OFFLOAD,
    ComponentResidencyError,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def get_layerwise_offload_component_names_for_pipeline(
    modules: Mapping[str, object],
    component_names: Sequence[str] | None = None,
) -> list[str]:
    """Resolve layerwise selectors against the current pipeline modules.

    Explicit unsupported component names are kept so callers can report them.
    """
    normalized_component_names = normalize_layerwise_offload_components(component_names)
    selected_component_names = (
        set(normalized_component_names)
        if normalized_component_names is not None
        else None
    )

    if selected_component_names is None:
        return [
            component_name
            for component_name, module in modules.items()
            if isinstance(module, LayerwiseOffloadableModuleMixin)
            and module.layerwise_offload_dit_group_enabled
        ]

    if LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected_component_names:
        return [
            component_name
            for component_name, module in modules.items()
            if isinstance(module, torch.nn.Module)
        ]

    explicit_component_names = selected_component_names - {LAYERWISE_OFFLOAD_DIT_GROUP}
    select_dit_group = LAYERWISE_OFFLOAD_DIT_GROUP in selected_component_names
    selected_pipeline_component_names: list[str] = []
    for component_name, module in modules.items():
        # A component can be absent (e.g. the refiner on the preview-only tier)
        # while its slot stays in the module dict; there is nothing to stream.
        if module is None:
            continue
        if layerwise_component_matches_any_selection(
            component_name, explicit_component_names
        ):
            selected_pipeline_component_names.append(component_name)
            continue
        if select_dit_group and (
            is_dit_component_name(component_name)
            or (
                isinstance(module, LayerwiseOffloadableModuleMixin)
                and module.layerwise_offload_dit_group_enabled
            )
        ):
            selected_pipeline_component_names.append(component_name)
    return selected_pipeline_component_names


def _cast_to_use_dtype(module: torch.nn.Module, *, dtype: torch.dtype | None) -> None:
    """Cast as every other placement does, before the host stores fix the dtype;
    mixed-dtype modules (such as fp32 norms in a bf16 model) keep theirs."""
    if dtype is None:
        return
    dtypes = {p.dtype for p in module.parameters() if p.is_floating_point()}
    if len(dtypes) == 1 and dtype not in dtypes:
        module.to(dtype=dtype)


def configure_layerwise_offload_modules(
    modules: Mapping[str, object],
    server_args: ServerArgs,
    component_names: Sequence[str] | None = None,
    warn_missing: bool = True,
    *,
    pin_budget: HostPinBudget | None = None,
    use_dtypes: Mapping[str, torch.dtype] | None = None,
) -> list[str]:
    """Configure layerwise offload for the given modules, from the given component_names

    Args:
        modules: the dict of {component_name: component}, containing the components to be chosen from
        component_names: list of component names. component with names not in this list shouldn't be configured

    Returns a list of component names of modules configured to be layerwise-offload
    """

    # components which has already been configured to be layerwise-offload
    configured_component_names: list[str] = []
    configured_module_ids: set[int] = set()
    normalized_component_names = normalize_layerwise_offload_components(component_names)
    selected_component_names = (
        set(normalized_component_names)
        if normalized_component_names is not None
        else None
    )
    select_all = (
        selected_component_names is not None
        and LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected_component_names
    )
    exact_layerwise_selectors = {
        selector
        for selector, mode in (server_args.component_residency or {}).items()
        if mode == LAYERWISE_OFFLOAD and selector not in COMPONENT_RESIDENCY_GROUPS
    }
    if server_args.component_residency is not None:
        selected_pipeline_component_names = [
            component_name
            for component_name, module in modules.items()
            if server_args.residency_mode(component_name) == LAYERWISE_OFFLOAD
            and (
                isinstance(module, torch.nn.Module)
                or component_name in exact_layerwise_selectors
            )
        ]
    else:
        required_resident = getattr(server_args, "_required_resident_components", ())
        selected_pipeline_component_names = [
            component_name
            for component_name in get_layerwise_offload_component_names_for_pipeline(
                modules,
                normalized_component_names,
            )
            if component_name not in required_resident
            and (
                server_args.auto_residency_mode(component_name) is None
                or server_args.residency_mode(component_name) == LAYERWISE_OFFLOAD
            )
        ]

    if (
        warn_missing
        and server_args.component_residency is not None
        and server_args.disagg_role == RoleType.MONOLITHIC
    ):
        missing_component_names = sorted(exact_layerwise_selectors - modules.keys())
        if missing_component_names:
            logger.warning(
                "Layerwise offload components are not currently loaded: %s. "
                "Available pipeline components: %s",
                missing_component_names,
                sorted(modules),
            )

    if warn_missing and selected_component_names is not None and not select_all:
        explicit_component_names = selected_component_names - {
            LAYERWISE_OFFLOAD_DIT_GROUP
        }
        missing_component_names = [
            selected_component_name
            for selected_component_name in explicit_component_names
            if not any(
                layerwise_component_matches_any_selection(
                    component_name, [selected_component_name]
                )
                for component_name in modules
            )
        ]
        if missing_component_names:
            logger.warning(
                "Layerwise offload components are not currently loaded: %s. "
                "Available pipeline components: %s",
                sorted(missing_component_names),
                sorted(modules),
            )

    unsupported_component_names = [
        component_name
        for component_name in selected_pipeline_component_names
        if not isinstance(modules[component_name], LayerwiseOffloadableModuleMixin)
    ]
    explicit_unsupported_component_names = [
        component_name
        for component_name in unsupported_component_names
        if (warn_missing and server_args.component_residency is None)
        or server_args.is_explicit_layerwise_offload_component(component_name)
    ]
    if explicit_unsupported_component_names:
        raise ComponentResidencyError(
            "Components selected for layerwise-offload do not support it: "
            f"{sorted(explicit_unsupported_component_names)}"
        )
    if unsupported_component_names:
        for component_name in unsupported_component_names:
            server_args.record_component_layerwise_capability(
                component_name, supported=False
            )
        selected_pipeline_component_names = [
            component_name
            for component_name in selected_pipeline_component_names
            if component_name not in unsupported_component_names
        ]
        logger.warning(
            "Auto layerwise selection skipped unsupported components; their "
            "existing placement remains active: %s",
            sorted(unsupported_component_names),
        )

    def _default_num_inference_steps() -> int:
        from sglang.multimodal_gen.registry import (
            get_model_info,
            get_pipeline_config_classes,
        )

        sampling_cls = None
        pipeline_class_name = server_args.pipeline_class_name
        if pipeline_class_name:
            config_classes = get_pipeline_config_classes(pipeline_class_name)
            if config_classes is not None:
                sampling_cls = config_classes[1]
        else:
            # The override is normally unset. Resolve the pipeline the way
            # build_pipeline does -- a cache hit by now -- because falling
            # back to 1 here turns the benefit ranking into a bare-bytes
            # ranking, and a once-per-request encoder can then outrank the
            # stepped DiT for the pin budget.
            model_path = getattr(server_args, "model_path", None)
            if model_path:
                model_info = get_model_info(
                    model_path,
                    backend=getattr(server_args, "backend", None),
                    model_id=getattr(server_args, "model_id", None),
                    revision=getattr(server_args, "revision", None),
                )
                if model_info is not None:
                    sampling_cls = model_info.sampling_param_cls
        if sampling_cls is None:
            return 1
        steps = getattr(sampling_cls(), "num_inference_steps", None)
        if not steps:
            return 1
        return max(1, int(steps))

    default_steps = _default_num_inference_steps()

    def _h2d_bytes_a_pin_would_save(name: str) -> int:
        """What pinning this component is worth, in bytes moved per request.

        A DiT under layerwise offload re-streams its layers on every denoise
        step; everything else transfers once. Ranking on the product rather
        than on "is it the DiT" matters for few-step models, where a large
        one-shot text encoder can move more bytes per request than a small DiT
        stepped four times.
        """
        module = modules[name]
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            return 0
        return pin_benefit_bytes(
            weight_bytes=module_weight_bytes(module),
            uses_per_request=(
                default_steps if module.layerwise_offload_dit_group_enabled else 1
            ),
        )

    # Offer the budget in descending order of what a pin saves, so the bytes
    # that would move most often claim it first. sorted() is stable, so equal
    # rankings keep their original order.
    selected_pipeline_component_names = sorted(
        selected_pipeline_component_names,
        key=_h2d_bytes_a_pin_would_save,
        reverse=True,
    )
    if pin_budget is None:
        pin_budget = server_args.host_pin_budget()
    logger.info("Layerwise offload host memory: %s", describe_host_memory())

    for component_name in selected_pipeline_component_names:
        module = modules[component_name]
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        server_args.record_component_layerwise_capability(
            component_name, supported=True
        )
        module_id = id(module)
        if module_id in configured_module_ids:
            # avoid duplicated configures on a same module
            continue

        configured_module_ids.add(module_id)

        if not is_layerwise_offloaded_module(module):
            _cast_to_use_dtype(module, dtype=(use_dtypes or {}).get(component_name))
            module.configure_layerwise_offload(
                server_args, pin_budget=pin_budget, component_name=component_name
            )
        if not is_layerwise_offloaded_module(module):
            raise ComponentResidencyError(
                f"Component {component_name!r} did not enable layerwise offload"
            )
        configured_component_names.append(component_name)

    if configured_component_names:
        # Report where the weights ended up, not just which components opted
        # in. The loader's per-component line runs before this, so it can only
        # ever describe the pre-offload placement.
        from sglang.multimodal_gen.runtime.loader.utils import (
            format_component_residency,
        )

        logger.info(
            "Layerwise offload summary: %s",
            ", ".join(
                f"{name} ({format_component_residency(modules[name])})"
                for name in configured_component_names
            ),
        )
    elif warn_missing:
        logger.debug("No selected pipeline component enabled layerwise offload")
    return configured_component_names
