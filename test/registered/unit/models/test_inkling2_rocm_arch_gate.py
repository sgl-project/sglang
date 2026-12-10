"""Inkling2's ROCm arch gate admits gfx950 and gfx942 and refuses other ROCm GPUs."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups.model_overrides import inkling_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _validate(monkeypatch, *, gfx95, gfx942, **cfg):
    monkeypatch.setattr(
        inkling_hip,
        "_hip_gpu_arch_name",
        lambda device: "gfx950" if gfx95 else "gfx942" if gfx942 else "gfx90a",
    )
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


@pytest.mark.parametrize(
    "base,step,tp,pp,dp,nnodes,expected",
    [
        (1, 1, 1, 1, 1, 1, [1]),
        (0, 2, 2, 1, 1, 1, [0, 2]),
        (1, 1, 1, 1, 2, 1, [1, 2]),
        (0, 1, 2, 2, 1, 1, [0, 1, 2, 3]),
        (0, 1, 8, 2, 1, 4, [0, 1, 2, 3]),
    ],
)
def test_gate_probes_assigned_worker_gpus(
    monkeypatch, base, step, tp, pp, dp, nnodes, expected
):
    seen = []
    monkeypatch.setattr(
        inkling_hip,
        "_hip_gpu_arch_name",
        lambda device: seen.append(device) or "gfx942:sramecc+:xnack-",
    )
    inkling_hip.validate(
        SimpleNamespace(
            base_gpu_id=base,
            gpu_id_step=step,
            tp_size=tp,
            pp_size=pp,
            dp_size=dp,
            nnodes=nnodes,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
    )
    assert seen == expected


def test_supported_device_zero_does_not_hide_unsupported_worker(monkeypatch):
    monkeypatch.setattr(
        inkling_hip,
        "_hip_gpu_arch_name",
        lambda device: "gfx942" if device == 0 else "gfx90a",
    )
    with pytest.raises(ValueError, match="assigned GPU 1 is gfx90a"):
        inkling_hip.validate(
            SimpleNamespace(
                base_gpu_id=1, moe_a2a_backend="none", moe_runner_backend="auto"
            )
        )


def test_gate_uses_triton_recovery_for_empty_torch_arch(monkeypatch):
    import torch

    from sglang.kernels.jit.utils.compile import toolchain

    probe = toolchain.cache_once(toolchain._hip_gpu_arch_name.__wrapped__)
    monkeypatch.setattr(inkling_hip, "_hip_gpu_arch_name", probe)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(gcnArchName=""),
    )
    monkeypatch.setattr(toolchain, "_triton_hip_arch", lambda device: "gfx942")
    inkling_hip.validate(
        SimpleNamespace(
            base_gpu_id=1, moe_a2a_backend="none", moe_runner_backend="auto"
        )
    )


@pytest.mark.parametrize("tp,dp", [(1, 2), (2, 1)])
def test_encoder_gate_matches_consecutive_devices(monkeypatch, tp, dp):
    seen = []

    def probe(device):
        seen.append(device)
        if device not in (1, 2):
            raise AssertionError("encoder does not launch on this device")
        return "gfx942"

    monkeypatch.setattr(inkling_hip, "_hip_gpu_arch_name", probe)
    inkling_hip.validate(
        SimpleNamespace(
            base_gpu_id=1,
            gpu_id_step=2,
            encoder_only=True,
            tp_size=tp,
            dp_size=dp,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
    )
    assert seen == [1, 2]


def test_ray_driver_does_not_probe_unassigned_local_devices(monkeypatch):
    def probe(device):
        raise AssertionError("the driver has no scheduler GPU assignment")

    monkeypatch.setattr(inkling_hip, "_hip_gpu_arch_name", probe)
    inkling_hip.validate(
        SimpleNamespace(
            use_ray=True,
            tp_size=4,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
    )


def test_ray_driver_still_refuses_megamoe(monkeypatch):
    with pytest.raises(ValueError, match="MegaMoE"):
        _validate(
            monkeypatch,
            gfx95=False,
            gfx942=True,
            use_ray=True,
            moe_a2a_backend="megamoe",
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
