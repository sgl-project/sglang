import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tuning_fused_moe_triton import _benchmark_cold, _resolve_l2_state


def test_required_config_path(tmp_path, monkeypatch):
    from sglang.srt.layers.moe.moe_runner.triton_utils import (
        fused_moe_triton_config as loader,
    )

    runtime = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    monkeypatch.setattr(loader, "get_exec", lambda: runtime)
    monkeypatch.setattr(loader, "get_device_name", lambda: "test_gpu")
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))
    filename = loader.get_config_file_name(40, 512, None)
    version = "triton_" + loader.triton.__version__.replace(".", "_")
    expected = tmp_path / "configs" / version / filename
    expected.parent.mkdir(parents=True)
    other = tmp_path / filename
    for path in (other, expected):
        path.write_text('{"1":{"BLOCK_SIZE_K":64}}')

    resolve = loader.get_moe_configs.__wrapped__
    assert resolve(40, 512, None, required_path=str(expected)) == {
        1: {"BLOCK_SIZE_K": 64}
    }
    with pytest.raises(ValueError, match="Resolved MoE config"):
        resolve(40, 512, None, required_path=str(other))
    expected.unlink()
    with pytest.raises(FileNotFoundError):
        resolve(40, 512, None, required_path=str(expected))
    runtime.deterministic.enable_deterministic_inference = True
    with pytest.raises(ValueError, match="Deterministic inference"):
        resolve(40, 512, None, required_path=str(expected))


def test_auto_policy():
    weights = torch.empty((4, 4), dtype=torch.uint8)
    with (
        patch("tuning_fused_moe_triton._is_hip", False),
        patch("tuning_fused_moe_triton._is_xpu", False),
        patch(
            "tuning_fused_moe_triton.current_arch",
            return_value=SimpleNamespace(l2_cache_bytes=16),
        ),
    ):
        assert _resolve_l2_state("auto", 1.5, 4, 1, 1, weights, weights) == "cold"
        assert _resolve_l2_state("auto", 1.5, 4, 4, 1, weights, weights) == "warm"
        with pytest.raises(ValueError):
            _resolve_l2_state("auto", float("nan"), 4, 1, 1, weights, weights)
    with patch("tuning_fused_moe_triton._is_hip", True):
        assert _resolve_l2_state("auto", 1.5, 4, 1, 1, weights, weights) == "warm"
        with pytest.raises(ValueError):
            _resolve_l2_state("cold", 1.5, 4, 1, 1, weights, weights)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA graph timing",
)
def test_cold_graph_replays():
    flushes, calls, order_errors, route, route_sum = torch.zeros(
        5, dtype=torch.int, device="cuda"
    ).unbind()
    amax = torch.amax

    def tracked_amax(buffer, *, out):
        amax(buffer, out=out)
        flushes.add_(1)

    def run():
        calls.add_(1)
        order_errors.add_(calls != flushes)
        route_sum.add_(route)

    def prepare(iteration):
        route.fill_(iteration + 1)

    with patch.object(torch, "amax", tracked_amax):
        latency_us = _benchmark_cold(run, prepare, num_iters=2)

    assert calls.item() == flushes.item() == 70
    assert order_errors.item() == 0
    assert route_sum.item() == 30
    assert math.isfinite(latency_us) and latency_us > 0
