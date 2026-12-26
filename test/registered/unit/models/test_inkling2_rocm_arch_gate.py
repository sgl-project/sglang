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
    args = (
        dict(
            moe_a2a_backend="none",
            moe_runner_backend="auto",
            encoder_only=False,
            base_gpu_id=0,
            tp_size=1,
            dp_size=1,
        )
        | cfg
    )
    inkling_hip.validate(SimpleNamespace(**args))


@pytest.mark.parametrize("arch", ["gfx950:sramecc+:xnack-", "gfx942:sramecc+:xnack-"])
def test_validated_archs_pass(monkeypatch, arch):
    _validate(monkeypatch, [arch] * 4)


def test_other_rocm_archs_refused(monkeypatch):
    with pytest.raises(ValueError, match="gfx942"):
        _validate(monkeypatch, ["gfx90a"])


def test_gate_ignores_unused_unsupported_gpus(monkeypatch):
    # An unused gfx90a must not block workers placed on the MI300X GPUs.
    _validate(monkeypatch, ["gfx942", "gfx90a", "gfx942"])


@pytest.mark.parametrize("tp_size, dp_size", [(2, 1), (1, 2)])
def test_encoder_checks_its_consecutive_gpus(monkeypatch, tp_size, dp_size):
    # The encoder's second rank (or DP encoder) would land on the gfx90a.
    archs = ["gfx90a", "gfx942", "gfx90a"]
    _validate(monkeypatch, archs, encoder_only=True, base_gpu_id=1)
    with pytest.raises(ValueError, match="gfx942"):
        _validate(
            monkeypatch,
            archs,
            encoder_only=True,
            base_gpu_id=1,
            tp_size=tp_size,
            dp_size=dp_size,
        )


@pytest.mark.parametrize("arch, ok", [("gfx942", True), ("gfx90a", False)])
def test_worker_checks_its_assigned_gpu(monkeypatch, arch, ok):
    """Each worker (Ray actor, DP replica, encoder) checks the GPU it was given."""
    from sglang.srt.models import inkling2 as model

    monkeypatch.setattr(model, "get_platform", lambda: SimpleNamespace(is_hip=True))
    monkeypatch.setattr(model.torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(
        model.torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(gcnArchName=arch if i == 2 else "gfx950"),
    )
    # Stop right after the arch check so the test needs no model setup.
    monkeypatch.setattr(model, "get_parallel", lambda: pytest.fail("arch passed"))
    with pytest.raises(BaseException, match="arch passed" if ok else "gfx90a"):
        model.Inkling2ForConditionalGeneration(SimpleNamespace())


def test_megamoe_still_refused_on_gfx942(monkeypatch):
    with pytest.raises(ValueError, match="MegaMoE"):
        _validate(monkeypatch, ["gfx942"], moe_a2a_backend="megamoe")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
