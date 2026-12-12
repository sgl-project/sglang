"""DeepSeek-V4 PCP4/DP4 layout: profiles, argument hooks and runtime seams.

This is the only module the composition root imports to make the local layout
available. Nothing in the generic engine or scheduler imports it.
"""

from __future__ import annotations

import os

from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang.srt.disaggregation.role_switch.layout import (
    RoleProfile,
    register_layout,
)
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

# ServerArgs is already imported by the launcher; the pipeline is deliberately lazy.
PIPELINE_TARGET = "sglang.srt.server_args.ServerArgs.resolve_once"
RESOLUTION_TARGET = "handle_pd_disaggregation"
_LAYOUT_NAME = "deepseek_v4_pcp4_dp4"
_registered = False


class LocalLayout:
    """Fixed-resource PCP4/DP4 time-sharing for DeepSeek V4."""

    name = _LAYOUT_NAME

    def install(self) -> None:
        global _registered
        if _registered:
            return
        # Install the startup gate first: partial later registration must fail closed.
        HookRegistry.register(PIPELINE_TARGET, _around_resolution, HookType.AROUND)
        register_resolution_hook(
            RESOLUTION_TARGET,
            provider="sglang-role-switch",
            capabilities={
                "local_role_switch": self.supports_local_role_switch,
                "fixed_ep_role_switch": self.supports_fixed_ep,
                "speculative_role_switch": self.supports_speculative_role_switch,
            },
        )(_resolve_pd)
        register_resolution_hook("validate_removed_options")(_early)
        register_resolution_hook("validate_deepep_v2_dispatch_token_budget")(_late)
        _registered = True
        if os.environ.get("SGLANG_ROLE_SWITCH_RUNTIME_ACTIVE") == "1":
            activate()

    def enabled(self) -> bool:
        from sglang.srt.disaggregation.role_switch.local import role_switch_config

        return role_switch_config.local_role_switch_enabled()

    def extension(self):
        from sglang.srt.disaggregation.role_switch.local.scheduler_hooks import (
            LocalRoleSwitchExtension,
        )

        return LocalRoleSwitchExtension()

    def role_profiles(self):
        from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
            fixed_dsv4_capabilities,
        )

        caps = fixed_dsv4_capabilities()
        result = {}
        for role in ("prefill", "decode"):
            layout = getattr(caps, role)
            result[role] = RoleProfile(
                role=role,
                attn_cp_size=layout.attn_cp_size,
                attn_dp_size=layout.attn_dp_size,
                attn_tp_size=layout.attn_tp_size,
                pp_size=layout.pp_size,
                ep_size=layout.ep_size,
                enable_prefill_cp=layout.enable_prefill_cp,
                cp_strategy=layout.cp_strategy,
            )
        return result

    def advertisement(self):
        from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
            advertisement,
        )

        return advertisement()

    def parse_config(self, value):
        from sglang.srt.disaggregation.role_switch.local.role_switch_profiles import (
            parse_role_switch_config,
        )

        return parse_role_switch_config(value)

    def resolve_profiles(self, server_args) -> None:
        from sglang.srt.disaggregation.role_switch.local.role_switch_profiles import (
            resolve_role_profiles,
        )

        resolve_role_profiles(server_args)

    def finalize_profiles(self, server_args) -> None:
        from sglang.srt.disaggregation.role_switch.local.role_switch_profiles import (
            finalize_role_profiles,
        )

        finalize_role_profiles(server_args)

    def supports_local_role_switch(self, server_args) -> bool:
        """Registration is the opt-in: this provider implements local mode."""
        return True

    def supports_fixed_ep(self, server_args) -> bool:
        from sglang.srt.disaggregation.role_switch.local.resolution import (
            supports_fixed_ep,
        )

        return supports_fixed_ep(server_args)

    def supports_speculative_role_switch(self, server_args) -> bool:
        from sglang.srt.arg_groups.model_override_base import resolved_view

        return resolved_view(server_args).speculative_algorithm in (
            "DSPARK",
            "EAGLE",
        ) and self.supports_fixed_ep(server_args)


LAYOUT = LocalLayout()


def register() -> None:
    """Composition-root entry: install the local layout once."""
    layout = register_layout(LAYOUT, default=True)
    layout.install()


def activate():
    from sglang.srt.disaggregation.role_switch.local.io import IPC_TYPES
    from sglang.srt.managers.io_struct import hook_custom_types

    # Before any runtime code can construct IPC channels or receive messages.
    hook_custom_types(*IPC_TYPES)
    HookRegistry.apply_hooks()
    assert_ready(runtime=True)
    # Spawned workers must activate before publishing their runtime context.
    os.environ["SGLANG_ROLE_SWITCH_RUNTIME_ACTIVE"] = "1"


def assert_ready(*, runtime=False):
    """Do not trust apply_hooks(), which logs and suppresses patch errors."""
    from sglang.srt.arg_groups.resolution_hooks import has_resolution_hook

    errors = []
    if not HookRegistry.is_applied(PIPELINE_TARGET, _around_resolution):
        errors.append(PIPELINE_TARGET)
    for name, hook in (
        (RESOLUTION_TARGET, _resolve_pd),
        ("validate_removed_options", _early),
        ("validate_deepep_v2_dispatch_token_budget", _late),
    ):
        provider = "sglang-role-switch" if name == RESOLUTION_TARGET else None
        if not has_resolution_hook(name, hook, provider=provider):
            errors.append(name)
    if runtime:
        from sglang.srt.disaggregation.role_switch.local.io import IPC_TYPES
        from sglang.srt.managers import io_struct

        if not all(io_struct.has_custom_type(cls) for cls in IPC_TYPES):
            errors.append("IPC decoder union")
    if errors:
        raise RuntimeError("role_switch layout incomplete: " + ", ".join(errors))


def _require_runtime():
    assert_ready()
    activate()


def _early(server_args, previous):
    if getattr(server_args, "pd_role_switch_config", None) is None:
        return previous(server_args)
    from sglang.srt.disaggregation.role_switch.local.resolution import early

    return early(server_args, previous)


def _late(server_args, previous):
    if getattr(server_args, "pd_role_switch_config", None) is None:
        return previous(server_args)
    from sglang.srt.disaggregation.role_switch.local.resolution import late

    return late(server_args, previous)


def _around_resolution(original, server_args):
    if not getattr(server_args, "pd_role_switch_local", False):
        return original(server_args)
    _require_runtime()
    return original(server_args)


def _resolve_pd(server_args, previous):
    if (
        not getattr(server_args, "pd_role_switch_local", False)
        and getattr(server_args, "pd_role_switch_controller_config", None) is None
    ):
        return previous(server_args)
    if getattr(server_args, "pd_role_switch_local", False):
        assert_ready(runtime=True)
    from sglang.srt.disaggregation.role_switch.local.resolution import pd

    return pd(server_args, previous)
