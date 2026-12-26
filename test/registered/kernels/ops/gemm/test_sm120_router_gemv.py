# SPDX-License-Identifier: Apache-2.0
"""Parity, CUDA-graph, and batch-invariant guard tests for SM120 zero-splitK router GEMV."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.sm120_router_gemv import (
    can_use_sm120_router_gemv,
    sm120_router_gemv,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(not _HAS_SM120, reason="SM120 required")
@pytest.mark.parametrize("rows", [1, 2, 4])
@torch.inference_mode()
def test_sm120_router_gemv_parity(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows + 77)
    x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05
    layer = SimpleNamespace(is_moe_router=True)
    with envs.SGLANG_SM120_ROUTER_NOSPLITK.override(True):
        assert can_use_sm120_router_gemv(x, w, None, layer)
        out = sm120_router_gemv(x, w)
    ref = F.linear(x.float(), w.float()).bfloat16()
    assert (out.float() - ref.float()).abs().max().item() <= 2e-2


@pytest.mark.skipif(not _HAS_SM120, reason="SM120 required")
@pytest.mark.parametrize("rows", [1, 2, 4])
@torch.inference_mode()
def test_sm120_router_gemv_cuda_graph(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows + 177)
    x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.05
    expected = sm120_router_gemv(x, w)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = sm120_router_gemv(x, w)
    g.replay()
    assert torch.equal(captured, expected)


def test_sm120_router_gemv_guards():
    x = torch.zeros(4, 2048, dtype=torch.bfloat16)
    w = torch.zeros(256, 2048, dtype=torch.bfloat16)
    layer = SimpleNamespace(is_moe_router=True)
    with envs.SGLANG_SM120_ROUTER_NOSPLITK.override(False):
        assert not can_use_sm120_router_gemv(x, w, None, layer)
    with envs.SGLANG_SM120_ROUTER_NOSPLITK.override(True):
        with patch(
            "sglang.kernels.ops.gemm.sm120_router_gemv.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            assert not can_use_sm120_router_gemv(x, w, None, layer)
        assert not can_use_sm120_router_gemv(x, w, None, SimpleNamespace(is_moe_router=False))
        for bad_m in (8, 16):
            x_bad = torch.zeros(bad_m, 2048, dtype=torch.bfloat16)
            assert not can_use_sm120_router_gemv(x_bad, w, None, layer)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
