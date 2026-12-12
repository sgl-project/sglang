"""The core layout registry accepts a new parallel combination without edits."""

import subprocess
import sys
from contextlib import contextmanager

import pytest

from sglang.srt.disaggregation.role_switch import extension
from sglang.srt.disaggregation.role_switch.extension import RoleSwitchExtension
from sglang.srt.disaggregation.role_switch.layout import (
    RoleProfile,
    default_layout,
    get_layout,
    register_layout,
    registered_layouts,
    reset_layouts_for_testing,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class FakeExtension(RoleSwitchExtension):
    marker = "fake"

    def skip_prefill_send(self, scheduler, req):
        return False


class FakeLayout:
    name = "fake_pcp2_dp2"

    def __init__(self, enabled=True):
        self.install_calls = 0
        self._enabled = enabled
        self._extension = FakeExtension()

    def install(self):
        self.install_calls += 1

    def enabled(self):
        return self._enabled

    def extension(self):
        return self._extension

    def role_profiles(self):
        return {
            "prefill": RoleProfile(
                role="prefill",
                attn_cp_size=2,
                attn_dp_size=1,
                attn_tp_size=1,
                pp_size=1,
                ep_size=2,
                enable_prefill_cp=True,
                cp_strategy="interleave",
            ),
            "decode": RoleProfile(
                role="decode",
                attn_cp_size=1,
                attn_dp_size=2,
                attn_tp_size=1,
                pp_size=1,
                ep_size=2,
                enable_prefill_cp=False,
                cp_strategy=None,
            ),
        }

    def advertisement(self):
        return {"single_instance": True, "wire_version": "fake"}

    def parse_config(self, value):
        return dict(value)

    def resolve_profiles(self, server_args):
        return None

    def finalize_profiles(self, server_args):
        return None


@contextmanager
def isolated_registry(monkeypatch):
    saved = registered_layouts()
    saved_default = default_layout()
    reset_layouts_for_testing()
    monkeypatch.setattr(extension, "_configured", None)
    try:
        yield
    finally:
        reset_layouts_for_testing()
        for provider in saved.values():
            register_layout(provider, default=provider is saved_default)
        monkeypatch.setattr(extension, "_configured", None)


def test_a_fake_layout_drives_profile_and_extension_seams(monkeypatch):
    with isolated_registry(monkeypatch):
        provider = register_layout(FakeLayout(), default=True)
        assert get_layout(provider.name) is provider
        assert default_layout() is provider
        assert provider.role_profiles()["prefill"].parallel() == {
            "attn_cp_size": 2,
            "attn_dp_size": 1,
            "attn_tp_size": 1,
            "pp_size": 1,
            "ep_size": 2,
        }
        assert isinstance(extension.active(), FakeExtension)


def test_disabled_layout_keeps_the_no_op_extension(monkeypatch):
    with isolated_registry(monkeypatch):
        provider = register_layout(FakeLayout(enabled=False), default=True)
        assert not isinstance(extension.active(), FakeExtension)
        monkeypatch.setattr(provider, "_enabled", True)
        assert isinstance(extension.active(), FakeExtension)


def test_register_is_idempotent_unless_replacing(monkeypatch):
    with isolated_registry(monkeypatch):
        first = register_layout(FakeLayout(), default=True)
        second = register_layout(FakeLayout(), default=True)
        assert second is first
        replacement = FakeLayout()
        replacement.name = first.name
        assert register_layout(replacement, replace=True) is replacement
        assert get_layout(first.name) is replacement


def test_unknown_layout_names_fail_closed(monkeypatch):
    with isolated_registry(monkeypatch):
        with pytest.raises(KeyError, match="unknown role-switch layout"):
            get_layout("missing")


def test_core_modules_do_not_import_a_concrete_layout():
    script = """
import sys
import sglang.srt.disaggregation.role_switch.layout  # noqa: F401
from sglang.srt.disaggregation.role_switch import extension
extension.active()
assert "sglang.srt.disaggregation.role_switch.local.layout" not in sys.modules
assert "sglang.srt.disaggregation.role_switch.local.scheduler_hooks" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
