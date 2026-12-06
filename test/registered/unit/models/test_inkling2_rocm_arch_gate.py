"""Inkling2's ROCm arch gate admits gfx950 and gfx942 and refuses other ROCm GPUs."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups.model_overrides import inkling_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _validate(monkeypatch, *, gfx95, gfx942, **cfg):
    monkeypatch.setattr(
        inkling_hip, "get_platform", lambda: SimpleNamespace(is_gfx95=gfx95)
    )
    monkeypatch.setattr(inkling_hip, "is_gfx942_supported", lambda: gfx942)
    args = dict(moe_a2a_backend="none", moe_runner_backend="auto") | cfg
    inkling_hip.validate(SimpleNamespace(**args))


@pytest.mark.parametrize("gfx95,gfx942", [(True, False), (False, True)])
def test_validated_archs_pass(monkeypatch, gfx95, gfx942):
    _validate(monkeypatch, gfx95=gfx95, gfx942=gfx942)


def test_other_rocm_archs_refused(monkeypatch):
    with pytest.raises(ValueError, match="gfx942"):
        _validate(monkeypatch, gfx95=False, gfx942=False)


def test_megamoe_still_refused_on_gfx942(monkeypatch):
    with pytest.raises(ValueError, match="MegaMoE"):
        _validate(monkeypatch, gfx95=False, gfx942=True, moe_a2a_backend="megamoe")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
