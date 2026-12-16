"""Inkling2's ROCm arch gate admits gfx950 and gfx942 and refuses other ROCm GPUs."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups.model_overrides import inkling_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _validate(monkeypatch, archs, **cfg):
    monkeypatch.setattr(inkling_hip.torch.cuda, "device_count", lambda: len(archs))
    monkeypatch.setattr(
        inkling_hip.torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(gcnArchName=archs[i]),
    )
    args = dict(moe_a2a_backend="none", moe_runner_backend="auto") | cfg
    inkling_hip.validate(SimpleNamespace(**args))


@pytest.mark.parametrize("arch", ["gfx950:sramecc+:xnack-", "gfx942:sramecc+:xnack-"])
def test_validated_archs_pass(monkeypatch, arch):
    _validate(monkeypatch, [arch] * 4)


def test_other_rocm_archs_refused(monkeypatch):
    with pytest.raises(ValueError, match="gfx942"):
        _validate(monkeypatch, ["gfx90a"])


def test_gate_checks_every_visible_gpu(monkeypatch):
    # MI300X on GPU 0 must not admit an unsupported GPU that --base-gpu-id, a DP
    # replica, an encoder rank or Ray could place a worker on.
    with pytest.raises(ValueError, match="gfx942"):
        _validate(monkeypatch, ["gfx942", "gfx90a"])


def test_megamoe_still_refused_on_gfx942(monkeypatch):
    with pytest.raises(ValueError, match="MegaMoE"):
        _validate(monkeypatch, ["gfx942"], moe_a2a_backend="megamoe")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
