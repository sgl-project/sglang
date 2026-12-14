"""Unit tests for L2 HiCache load-back overhead, pipelining, and physical hooks."""

import pytest
import torch
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang.forward_timing import (
    compute_pipelined_step_timing,
)
from sglang_simulator.simulation.sglang.mem_pool_host import (
    _install_transport_methods,
    _sim_backup_from_device_all_layer,
    _sim_load_to_device_per_layer,
)
from sglang_simulator.simulation.types import PlatformConfig


@pytest.fixture(autouse=True)
def _reset_state_and_platform(monkeypatch):
    StateManager.reset()
    platform = PlatformConfig(
        device="a100_sxm",
        memory_read_bandwidth_gb=32.0,
        memory_write_bandwidth_gb=32.0,
    )
    monkeypatch.setattr(
        ConfigManager, "get_platform_config", classmethod(lambda cls: platform)
    )
    monkeypatch.setattr(
        ConfigManager, "get_scheduler_config", classmethod(lambda cls: None)
    )
    yield
    StateManager.reset()


def test_kernel_vs_direct_fragmented_load():
    class _Pool:
        layer_num = 28
        dtype = torch.bfloat16

        def get_size_per_token(self) -> float:
            return 57344.0

    pool = _Pool()
    idx = torch.arange(0, 400, 2, dtype=torch.int64)  # 200 non-contiguous segments

    for layer_id in range(28):
        _sim_load_to_device_per_layer(pool, None, idx, idx, layer_id, "kernel")
    kernel_dur, kernel_layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    kernel_stats = StateManager.pop_hicache_l2_load_stats()

    for layer_id in range(28):
        _sim_load_to_device_per_layer(pool, None, idx, idx, layer_id, "direct")
    direct_dur, direct_layers = StateManager.pop_hicache_l2_load_dur_and_layers()

    assert kernel_layers == direct_layers == 28
    assert kernel_stats["h2d_load_call_count"] == 28
    assert kernel_stats["h2d_load_segment_count"] == 28 * 200
    assert direct_dur - kernel_dur == pytest.approx(28 * 199 * 6.67e-6, rel=1e-4)


def test_physical_hooks_and_unified_envelope_layer_zero():
    class _Base:
        def __init__(self):
            pass

        def load_to_device_per_layer(self, *a, **kw): ...
        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    class _Overriding(_Base):
        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    class _Delegating(_Base):
        pass

    _install_transport_methods(_Overriding)
    _install_transport_methods(_Delegating)

    assert (
        _Overriding.load_to_device_per_layer_physical is _sim_load_to_device_per_layer
    )
    assert (
        _Overriding.backup_from_device_all_layer_physical
        is _sim_backup_from_device_all_layer
    )
    assert "load_to_device_per_layer_physical" not in _Delegating.__dict__

    class _EnvelopePool:
        slot_page_size = 64
        _shared_backing = object()
        item_bytes = 64 * 57344
        layer_num = 1
        page_aligned_only = True

        def _has_transfer_indices(self, h, d):
            return len(h) > 0

        def _to_page_indices(self, idx):
            return idx[:: self.slot_page_size] // self.slot_page_size

    idx = torch.arange(0, 128, dtype=torch.int64)
    for layer_id in range(28):
        _sim_load_to_device_per_layer(
            _EnvelopePool(), None, idx, idx, layer_id, "kernel"
        )
    dur, layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    stats = StateManager.pop_hicache_l2_load_stats()

    assert dur > 0
    assert layers == 1
    assert stats["h2d_load_call_count"] == 1
    assert stats["h2d_load_bytes"] == pytest.approx(2 * 64 * 57344)


@pytest.mark.parametrize(
    (
        "prev_ready",
        "upstream",
        "stage_dur",
        "load_dur",
        "layers",
        "exp_ready",
        "exp_vis",
    ),
    [
        # Compute-bound layer-wise overlap: visible stall = load / L
        (0.0, 0.0, 0.020, 0.007, 28, 10.020 + 0.007 / 28, 0.007 / 28),
        # H2D-bound layer-wise overlap: ready = now + load + fwd / L
        (0.0, 0.0, 0.015, 0.022, 28, 10.022 + 0.015 / 28, 0.007 + 0.015 / 28),
        # Single-shot all-layer pool (L=1): fully serialized
        (0.0, 0.0, 0.020, 0.007, 1, 10.027, 0.007),
        # Hidden behind prior forward or PP upstream activation
        (10.030, 0.0, 0.020, 0.010, 28, 10.050, 0.0),
        (10.005, 10.025, 0.010, 0.015, 14, 10.035, 0.0),
    ],
)
def test_compute_pipelined_step_timing(
    prev_ready, upstream, stage_dur, load_dur, layers, exp_ready, exp_vis
):
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=prev_ready,
        upstream_ready_at=upstream,
        stage_duration=stage_dur,
        load_duration=load_dur,
        load_layers=layers,
    )
    assert ready == pytest.approx(exp_ready)
    assert vis == pytest.approx(exp_vis)
