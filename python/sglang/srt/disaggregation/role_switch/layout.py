"""Pluggable role-switch layouts.

A layout owns everything that is specific to one parallel shape: the startup
profiles, the argument-resolution hooks, the advertised capabilities and the
runtime extension that implements the core's seams. The core engine and the
scheduler never import a layout; they look it up here.

To add a different parallel combination, implement :class:`LayoutProvider`,
call :func:`register_layout` once at process start, and supply a
:class:`~sglang.srt.disaggregation.role_switch.extension.RoleSwitchExtension`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from sglang.srt.disaggregation.role_switch.extension import RoleSwitchExtension


@dataclass(frozen=True)
class RoleProfile:
    """One role's fixed parallel shape."""

    role: str
    attn_cp_size: int
    attn_dp_size: int
    attn_tp_size: int
    pp_size: int
    ep_size: int
    enable_prefill_cp: bool
    cp_strategy: Optional[str]

    def parallel(self) -> dict:
        return {
            "attn_cp_size": self.attn_cp_size,
            "attn_dp_size": self.attn_dp_size,
            "attn_tp_size": self.attn_tp_size,
            "pp_size": self.pp_size,
            "ep_size": self.ep_size,
        }


@runtime_checkable
class LayoutProvider(Protocol):
    """A complete role-switch layout. Only the composition root imports one."""

    name: str

    def install(self) -> None:
        """Register argument-resolution hooks and the startup gate, idempotently."""

    def enabled(self) -> bool:
        """Whether this layout's runtime is enabled for the current process."""

    def extension(self) -> RoleSwitchExtension:
        """Return the runtime seam implementation for this layout."""

    def role_profiles(self) -> Mapping[str, RoleProfile]:
        """The advertised startup profiles, keyed by role name."""

    def advertisement(self) -> Mapping[str, Any]:
        """The stable capabilities published through ``/server_info``."""

    def parse_config(self, value: Any) -> Any:
        """Parse ``--pd-role-switch-config`` into this layout's typed config."""

    def resolve_profiles(self, server_args: Any) -> None:
        """Expand and validate per-role profiles on ``server_args``."""

    def finalize_profiles(self, server_args: Any) -> None:
        """Publish the resolved profiles once core validation has run."""


_LAYOUTS: dict[str, LayoutProvider] = {}
_DEFAULT: Optional[LayoutProvider] = None


def register_layout(
    provider: LayoutProvider, *, default: bool = False, replace: bool = False
) -> LayoutProvider:
    """Register a layout. The composition root marks one as the default."""
    global _DEFAULT
    if not replace and provider.name in _LAYOUTS:
        if default and _DEFAULT is None:
            _DEFAULT = _LAYOUTS[provider.name]
        return _LAYOUTS[provider.name]
    _LAYOUTS[provider.name] = provider
    if default or _DEFAULT is None:
        _DEFAULT = provider
    return provider


def get_layout(name: str) -> LayoutProvider:
    try:
        return _LAYOUTS[name]
    except KeyError:
        raise KeyError(
            f"unknown role-switch layout {name!r}; registered: {sorted(_LAYOUTS)}"
        ) from None


def default_layout() -> Optional[LayoutProvider]:
    return _DEFAULT


def registered_layouts() -> Mapping[str, LayoutProvider]:
    return dict(_LAYOUTS)


def reset_layouts_for_testing() -> None:
    """Test hook: forget every layout so a fresh process state can be modeled."""
    global _DEFAULT
    _LAYOUTS.clear()
    _DEFAULT = None
