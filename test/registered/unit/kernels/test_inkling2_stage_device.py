"""Router stage policy follows the weight device, including nonzero worker GPUs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.jit.utils.compile import toolchain
from sglang.kernels.ops.gemm import inkling2_linear as linear
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def hip_policy(monkeypatch):
    linear._hip_uses_native_k_group_stages.cache_clear()
    linear._k_group_partials_stages.cache_clear()
    monkeypatch.setattr(linear, "_is_hip", True)
    calls = []

    def arch(device):
        calls.append(device)
        return "gfx950" if device == 0 else "gfx942"

    monkeypatch.setattr(toolchain, "_hip_gpu_arch_name", arch)
    yield calls
    linear._hip_uses_native_k_group_stages.cache_clear()
    linear._k_group_partials_stages.cache_clear()


def test_stage_shortcut_is_cached_separately_for_each_weight_device(hip_policy):
    for _ in range(3):
        assert linear.use_native_k_group_stages(torch.device("cuda", 0))
        assert not linear.use_native_k_group_stages(torch.device("cuda", 1))
    assert hip_policy == [0, 1]


def test_unindexed_cuda_device_follows_current_worker(monkeypatch, hip_policy):
    worker = [0]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: worker[0])
    assert linear.use_native_k_group_stages(torch.device("cuda"))
    worker[0] = 1
    assert not linear.use_native_k_group_stages(torch.device("cuda"))
    assert hip_policy == [0, 1]


def test_cuda_policy_never_queries_hip(monkeypatch):
    monkeypatch.setattr(linear, "_is_hip", False)
    monkeypatch.setattr(
        linear,
        "_hip_uses_native_k_group_stages",
        lambda device: pytest.fail("HIP probe on CUDA"),
    )
    assert linear.use_native_k_group_stages(torch.device("cuda", 1))


def test_mixed_gpu_generic_launch_fits_the_worker_lds(monkeypatch, hip_policy):
    # Import/driver GPU 0 is gfx950; the serving weight and activation use GPU 1.
    assert linear.use_native_k_group_stages(torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(linear, "is_arch_support_pdl", lambda: False)
    lds_calls = []
    monkeypatch.setattr(
        linear,
        "lds_layout",
        lambda device: lds_calls.append(device) or (64 * 1024, True),
    )
    stages = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                stages.append(kwargs["num_stages"])

            return launch

    monkeypatch.setattr(linear, "_linear_k_group_partials", Kernel())

    class Input:
        shape = (128, 4608)
        device = torch.device("cuda", 1)

        def stride(self, axis):
            return self.shape[1]

        def element_size(self):
            return 2

    class Weight:
        shape = (384, 4608)
        device = torch.device("cuda", 1)

        def stride(self, axis):
            return self.shape[1]

    for _ in range(3):
        linear._launch_k_group_partials(Input(), Weight(), None, 5)
    assert stages == [2, 2, 2]
    assert hip_policy == [0, 1]
    assert lds_calls == [1]


def _gate():
    return moe.Inkling2Gate(
        SimpleNamespace(
            num_experts_per_tok=8,
            route_scale=1.0,
            n_routed_experts=8,
            hidden_size=32,
            use_gate_bias=False,
        )
    )


def test_gate_refreshes_bound_policy_when_module_weights_move(monkeypatch):
    devices = []

    def policy(device):
        devices.append(device.type)
        return device.type == "meta"

    monkeypatch.setattr(moe, "use_native_k_group_stages", policy)
    gate = _gate()
    assert not gate._native_k_group_stages
    gate.to(device="meta")
    assert gate._native_k_group_stages
    gate.to_empty(device="cpu")
    assert not gate._native_k_group_stages
    assert devices == ["cpu", "meta", "cpu"]


@pytest.mark.parametrize("native", [False, True], ids=["gfx942", "gfx950"])
def test_gate_forwards_bound_policy_without_per_launch_probes(monkeypatch, native):
    monkeypatch.setattr(moe, "use_native_k_group_stages", lambda device: native)
    gate = _gate()
    monkeypatch.setattr(
        moe,
        "use_native_k_group_stages",
        lambda device: pytest.fail("stage policy probed during forward"),
    )
    monkeypatch.setattr(moe, "uses_k_groups", lambda x, weight: True)
    policies = []
    monkeypatch.setattr(
        moe,
        "linear_k_group_partials",
        lambda x, weight, *, native_stages: policies.append(native_stages),
    )
    # In-place weight reloads preserve the device and must retain the bound policy.
    gate.weight.data.zero_()
    for _ in range(3):
        gate.partials(torch.empty(1, 32))
    assert policies == [native, native, native]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
