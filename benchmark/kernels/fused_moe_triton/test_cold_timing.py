import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tuning_fused_moe_triton import _benchmark_cold, _resolve_l2_state


def test_auto_policy():
    weights = torch.empty((4, 4), dtype=torch.uint8)
    with patch("tuning_fused_moe_triton._is_hip", False), patch(
        "tuning_fused_moe_triton._is_xpu", False
    ), patch(
        "tuning_fused_moe_triton.current_arch",
        return_value=SimpleNamespace(l2_cache_bytes=16),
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
