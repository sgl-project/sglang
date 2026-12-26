# SPDX-License-Identifier: Apache-2.0
"""Numerical parity, determinism, and CUDA graph tests for SM120 HC mix."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix_sm120 import (
    can_use_hc_mix_sm120,
    hc_mix_sm120,
    hc_norm_mix_sm120,
)
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)),
    reason="SM120 required",
)


def _reference_mix(
    normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    t = F.silu((normed.float() @ down.float().T) / 4.0).to(torch.bfloat16)
    gate = torch.sigmoid(t.float() @ up.float().T).unflatten(-1, (4, 2048))
    return (
        (gate * normed.float().unflatten(-1, (4, 2048))).mean(dim=-2).to(torch.bfloat16)
    )


def _make_inputs(rows: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (
        torch.randn((rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.5
    )
    norm_w = (
        torch.randn((8192,), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
    )
    down = (
        torch.randn((256, 8192), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.05
    )
    up = (
        torch.randn((8192, 256), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.05
    )
    return x, norm_w, down, up


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 7, 8, 12, 16])
@torch.inference_mode()
def test_hc_mix_sm120_parity_and_determinism(rows: int):
    x, norm_w, down, up = _make_inputs(rows, seed=300 + rows)
    eps = 1e-6
    assert can_use_hc_mix_sm120(x, down, up, 4, 2048, norm_w)

    mixed, normed = hc_norm_mix_sm120(x, norm_w, down, up, eps)
    ref_normed = grouped_gemma_rmsnorm(x, norm_w, 2048, eps)
    # Fused norm must be bit-identical to grouped_gemma_rmsnorm.
    assert torch.equal(normed, ref_normed)

    ref_mixed = _reference_mix(ref_normed, down, up)
    torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)

    # Pre-normalized mix path must match fused mix bit-identically.
    mixed_only = hc_mix_sm120(normed, down, up)
    assert torch.equal(mixed, mixed_only)

    # Row-independence: row 0 must be identical whether run alone or in a batch.
    mixed_row0, normed_row0 = hc_norm_mix_sm120(
        x[:1].contiguous(), norm_w, down, up, eps
    )
    assert torch.equal(normed[0], normed_row0[0])
    assert torch.equal(mixed[0], mixed_row0[0])


@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
@torch.inference_mode()
def test_hc_mix_sm120_cuda_graph(rows: int):
    x, norm_w, down, up = _make_inputs(rows, seed=400 + rows)
    expected_mixed, expected_normed = hc_norm_mix_sm120(x, norm_w, down, up, 1e-6)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_mixed, cap_normed = hc_norm_mix_sm120(x, norm_w, down, up, 1e-6)
    g.replay()
    assert torch.equal(cap_mixed, expected_mixed)
    assert torch.equal(cap_normed, expected_normed)


# The SM120 kernels round differently from the generic mix, so batch-invariant
# mode must not use them: a row would depend on whether its batch fits in 16 rows.
_SM120_HC_KERNELS = [
    ("sglang.kernels.ops.gemm.hc_mix_sm120", "hc_norm_mix_sm120"),
    ("sglang.kernels.ops.gemm.hc_mix_sm120", "hc_mix_sm120"),
    ("sglang.kernels.ops.gemm.hc_boundary_sm120", "hc_boundary_sm120"),
]


def _spied_gated_residual(monkeypatch, request_rows):
    import importlib

    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.layers.quantization import unquant

    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", request_rows)
    calls = []
    for module_name, name in _SM120_HC_KERNELS:
        module = importlib.import_module(module_name)
        kernel = getattr(module, name)
        monkeypatch.setattr(
            module,
            name,
            lambda *args, _k=kernel, _n=name, **kwargs: (
                calls.append(_n),
                _k(*args, **kwargs),
            )[1],
        )
    config = HyperConnectionConfig(
        hc_count=4, hidden_size=2048, hc_lowrank=256, hc_per_branch_norm=True
    )
    hc = GatedResidual(config, use_combine=False).cuda().to(torch.bfloat16)
    return hc, calls


@torch.inference_mode()
def test_batch_invariant_mode_skips_the_sm120_hc_kernels(monkeypatch):
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

    hc, calls = _spied_gated_residual(monkeypatch, request_rows=8)
    x = torch.randn(8, 4 * 2048, device="cuda", dtype=torch.bfloat16)
    hc.mix(x)
    assert calls
    calls.clear()
    with set_batch_invariant_mode(True):
        hc.mix(x)
    assert calls == []


@torch.inference_mode()
@pytest.mark.parametrize(
    "request_rows, rows, used",
    [
        (8, 1, True),
        (8, 8, True),
        (8, 9, False),
        (4, 5, False),
        (32, 16, True),
        (32, 17, False),
        (0, 1, False),
    ],
)
def test_sm120_hc_kernels_serve_one_qwen_request(monkeypatch, request_rows, rows, used):
    """Only up to one request's rows (0 off SM120 or for non-Qwen models), capped at 16."""
    hc, calls = _spied_gated_residual(monkeypatch, request_rows)
    hc.mix(torch.randn(rows, 4 * 2048, device="cuda", dtype=torch.bfloat16))
    assert bool(calls) == used


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
