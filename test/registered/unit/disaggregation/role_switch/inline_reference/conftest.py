"""Parity tests exercise installed method hooks, not removed inline symbols."""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def runtime_hooks(request, monkeypatch):
    from sglang.srt.disaggregation.role_switch import extension
    from sglang.srt.disaggregation.role_switch.local.layout import activate, register
    from sglang.srt.plugins.hook_registry import HookRegistry

    register()
    HookRegistry.apply_hooks()
    activate()
    monkeypatch.delenv("SGLANG_ROLE_SWITCH_RUNTIME_ACTIVE", raising=False)
    # ``active()`` caches its answer once the runtime context is published.
    extension.reset_for_testing()
    if request.node.name in {
        "test_local_flag_includes_carry_and_ignores_removed_envs",
        "test_flag_publication_snapshot_reset",
        "test_disabled_dispatch_is_untouched",
    }:
        yield
    else:
        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
            return_value=True,
        ):
            yield
    extension.reset_for_testing()
