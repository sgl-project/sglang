"""The in-tree bootstrap installs the provider without importing runtime modules."""

import os
import subprocess
import sys

from sglang.srt.disaggregation.role_switch import bootstrap
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def test_install_is_idempotent_and_applies_startup_hooks():
    from sglang.srt.disaggregation.role_switch.local import layout
    from sglang.srt.plugins.hook_registry import HookRegistry

    bootstrap.install()
    bootstrap.install()

    assert HookRegistry.is_applied(layout.PIPELINE_TARGET, layout._around_resolution)


def test_install_keeps_runtime_modules_lazy():
    script = """
import sys
from sglang.srt.disaggregation.role_switch import bootstrap

bootstrap.install()
assert "sglang.srt.disaggregation.role_switch.local.role_switch_resources" not in sys.modules
assert "sglang.srt.disaggregation.role_switch.local.scheduler_hooks" not in sys.modules
"""
    env = os.environ.copy()
    env.pop("SGLANG_ROLE_SWITCH_RUNTIME_ACTIVE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
