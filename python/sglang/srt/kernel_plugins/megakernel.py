# SPDX-License-Identifier: Apache-2.0
"""Launcher and child-process selection of out-of-tree megakernel providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.kernels.plugin_kernels.megakernel.spec import (
    MEGAKERNEL_API_VERSION,
    MegakernelSpec,
    find_spec,
    find_target_registration,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


class MegakernelSelection(msgspec.Struct, frozen=True):
    """Provider identity carried by the resolved launch to child processes."""

    architecture: str
    target: str
    path: str
    api_version: int


def get_oot_megakernel_selection(server_args: ServerArgs) -> MegakernelSelection | None:
    return getattr(server_args, "_oot_megakernel_selection", None)


def model_forward_enabled() -> bool:
    """Whether this server runs the --model-forward-backend provider."""
    from sglang.srt.runtime_context import get_context, get_exec

    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().kernel.model_forward_backend is not None


def select_oot_megakernel(server_args: ServerArgs) -> None:
    """Validate platform support and resolve an exact OOT registration."""
    from sglang.srt.platforms import current_platform

    cfg = resolving_view(server_args)
    flag = "--enable-megakernel"
    if cfg.model_forward_backend is not None:
        flag = "--model-forward-backend"
        if cfg.model_forward_backend != "mono":
            raise ValueError(f"{flag}: unknown backend {cfg.model_forward_backend!r}")
        if not current_platform.is_rocm() or cfg.enable_megakernel or cfg.use_ray:
            raise ValueError(
                f"{flag} requires ROCm without --enable-megakernel or --use-ray"
            )
    elif not cfg.enable_megakernel or current_platform.is_cuda():
        return
    elif not (
        current_platform.is_out_of_tree()
        and current_platform.capabilities.supports_megakernel
    ):
        raise ValueError(
            f"--enable-megakernel is unsupported on {current_platform.device_name}"
        )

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
            f"{flag}: no provider is registered for "
            f"{hf_config.architectures} on {target}"
        )

    architecture, path = registration
    for name in (
        "enable_amd_monokernel",
        "enable_xpu_monokernel",
        "enable_t_head_monokernel",
    ):
        if getattr(cfg, name, False):
            raise ValueError(f"{flag} cannot be used with --{name.replace('_', '-')}")
    server_args._oot_megakernel_selection = MegakernelSelection(
        architecture, target, path, MEGAKERNEL_API_VERSION
    )


def load_selected_oot_megakernel(server_args: ServerArgs) -> MegakernelSpec | None:
    """Resolve the selected provider against this process's existing registry."""
    selection = get_oot_megakernel_selection(server_args)
    if selection is None:
        return None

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
    spec, reason = find_spec(
        architectures=[selection.architecture],
        isa=selection.target,
        allow_default=False,
    )
    if spec is None:
        raise ValueError(f"cannot load the selected megakernel: {reason}")
    if spec.api_version != selection.api_version:
        raise ValueError(
            f"megakernel {selection.path!r} uses API {spec.api_version}; "
            f"the launcher selected API {selection.api_version}"
        )
    return spec


def validate_oot_megakernel(server_args: ServerArgs) -> None:
    """Validate the selected spec against the final resolved launch settings."""
    spec = load_selected_oot_megakernel(server_args)
    if spec is None:
        return

    from sglang.srt.kernel_plugins.nvidia.binding import (
        megakernel_config_disable_reasons,
    )

    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    selection = get_oot_megakernel_selection(server_args)
    if selection.architecture not in (model_config.hf_config.architectures or ()):
        raise ValueError(f"model architecture changed after selecting {selection}")
    reasons = megakernel_config_disable_reasons(
        spec=spec, cfg=cfg, hf_config=model_config.hf_config, model_config=model_config
    )
    if reasons:
        raise ValueError(
            f"megakernel {spec.name} cannot serve this setup:\n  - "
            + "\n  - ".join(reasons)
        )


def check_oot_megakernel_worker(server_args: ServerArgs) -> None:
    """Keep a selected provider from reaching the stock model worker."""
    spec = load_selected_oot_megakernel(server_args)
    if spec is not None and resolving_view(server_args).model_forward_backend is None:
        raise ValueError(
            "this SGLang build can select the out-of-tree megakernel but "
            "does not yet support installing it in a model worker"
        )
