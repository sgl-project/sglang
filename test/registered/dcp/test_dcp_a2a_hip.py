"""Derived-property and negative-branch tests for ROCm fused DCP8 all-to-all + LSE combine."""

import contextlib
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsa import dcp_a2a_hip
from sglang.srt.layers.attention.dsa import dcp_a2a_comm_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _fake_comm(device: torch.device) -> dcp_a2a_hip.DcpLLComm:
    return dcp_a2a_hip.DcpLLComm(
        comm=SimpleNamespace(_ptr=1),
        data_ptrs=torch.zeros(dcp_a2a_hip.WORLD_SIZE, dtype=torch.int64),
        epochs=torch.zeros(dcp_a2a_hip.NUM_BLOCKS, dtype=torch.int32, device=device),
    )


def test_dcp_a2a_hip_shape_eligibility_rejects_cpu_and_none_comm() -> None:
    """Negative-branch contract: CPU tensors and a None communicator are rejected."""
    cpu_comm = _fake_comm(torch.device("cpu"))
    assert not dcp_a2a_hip.dcp_a2a_hip_shape_eligible(
        torch.zeros(8, 96, 128, dtype=torch.bfloat16),
        torch.zeros(8, 96, dtype=torch.float32),
        cpu_comm,
    )
    assert not dcp_a2a_hip.dcp_a2a_hip_shape_eligible(
        torch.zeros(8, 96, 128, dtype=torch.bfloat16),
        torch.zeros(8, 96, dtype=torch.float32),
        None,
    )


def test_dcp_a2a_comm_hip_init_aborts_collectively_when_capturing(monkeypatch) -> None:
    """Bug regression: init_dcp_ll_comm_hip agrees collectively and skips IPC alloc when capturing."""
    alloc_called = False
    gathered: list[bool] = []

    def fail_alloc(*args, **kwargs):
        nonlocal alloc_called
        alloc_called = True
        raise AssertionError("must not allocate IPC buffers during capture")

    def fake_all_gather(out_list, obj, group=None):
        gathered.append(obj)
        for i in range(len(out_list)):
            out_list[i] = obj

    monkeypatch.setattr(dcp_a2a_comm_hip, "is_hip", lambda: True)
    monkeypatch.setattr(dcp_a2a_comm_hip, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(dcp_a2a_comm_hip, "_alloc_ipc_cached_buffers", fail_alloc)
    monkeypatch.setattr(dcp_a2a_comm_hip.dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: contextlib.nullcontext())

    fake_group = SimpleNamespace(world_size=8, cpu_group=object(), rank_in_group=0)
    assert (
        dcp_a2a_comm_hip.init_dcp_ll_comm_hip(fake_group, torch.device("cuda", 0))
        is None
    )
    assert gathered == [False, None, False]
    assert not alloc_called


def test_dcp_a2a_forward_lookup_is_non_collective_and_fallback_works(
    monkeypatch,
) -> None:
    """Negative-branch contract: uninitialized group returns None via O(1) lookup and falls back."""
    calls: list[str] = []

    def fake_std(out, lse, group, *, is_lse_base_on_e, comm_backend):
        calls.append(comm_backend)
        return out[:, : out.shape[1] // 8, :]

    monkeypatch.setattr(dcp_a2a_comm_hip, "dcp_a2a_lse_reduce", fake_std)
    out = torch.zeros(8, 96, 128, dtype=torch.bfloat16)
    lse = torch.zeros(8, 96, dtype=torch.float32)
    fake_group = SimpleNamespace(world_size=8)

    dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
        out, lse, fake_group, is_lse_base_on_e=True, comm_backend="fi_a2a"
    )
    dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
        out, lse, fake_group, is_lse_base_on_e=False, comm_backend="a2a"
    )
    assert calls == ["fi_a2a", "a2a"]


def test_dcp_a2a_destroy_hook_wraps_once_and_runs_teardown(monkeypatch) -> None:
    """Derived property: _install_destroy_hook binds cp_group.destroy once and tears down before orig."""
    events: list[str] = []
    monkeypatch.setattr(
        dcp_a2a_comm_hip,
        "destroy_all_dcp_ll_comms_hip",
        lambda grp: events.append("teardown"),
    )

    class _FakeGroup:
        def destroy(self):
            events.append("orig_destroy")
            return "ok"

    grp = _FakeGroup()
    dcp_a2a_comm_hip._install_destroy_hook(grp)
    dcp_a2a_comm_hip._install_destroy_hook(grp)
    assert grp.destroy() == "ok"
    assert events == ["teardown", "orig_destroy"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
