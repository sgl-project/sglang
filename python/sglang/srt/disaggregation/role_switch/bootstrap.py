"""Process-entry installation for the in-tree local role switch.

``install()`` registers the default layout's argument-resolution provider and
startup gate. It imports none of the runtime modules. With
``--pd-role-switch-local`` off, the only process-visible change is an
argument-resolution wrapper that calls the built-in step unchanged.
"""

from __future__ import annotations

_installed = False


def install() -> None:
    """Register the default layout once per process."""
    global _installed
    if _installed:
        return
    _installed = True

    from sglang.srt.disaggregation.role_switch.local import layout
    from sglang.srt.plugins.hook_registry import HookRegistry

    layout.register()
    # Entry points normally get this from load_plugins(); install() may run
    # before or after it, so apply the startup hooks here as well.
    HookRegistry.apply_hooks()
