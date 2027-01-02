# SPDX-License-Identifier: Apache-2.0
"""Parity, determinism, and CUDA graph tests for the SM90 fused HC boundary
and prefill combine+RMSNorm kernels."""

import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.hc_combine import hc_combine
from sglang.kernels.ops.gemm.hc_boundary_sm90 import (
    hc_boundary_apply_sm90,
    hc_boundary_sm90,
    hc_combine_norm_sm90,
    hc_mix_sm90,
    hc_norm_mix_sm90,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-large")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="SM90 required",
)

EPS = 1e-6


def _make_stage(gen):
    def rnd(*shape, scale):
        return (
            torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)
            * scale
        )

    return dict(
        norm_w=rnd(8192, scale=0.1),
        down=rnd(256, 8192, scale=0.05),
        up=rnd(8192, 256, scale=0.05),
        inject=rnd(4, 8192, scale=0.05),
    )


def _ref_grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    x_f = x.view(-1, 4, 2048).float()
    w_f = weight.view(1, 4, 2048).float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms * (1.0 + w_f)).view_as(x).to(torch.bfloat16)


def _ref_mix(
    normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    n_f = normed.float()
    t = torch.nn.functional.silu((n_f @ down.float().T) / 4.0).to(torch.bfloat16)
    gate = torch.sigmoid(t.float() @ up.float().T)
    mixed = (gate * n_f).view(-1, 4, 2048).mean(dim=1)
    return mixed.to(torch.bfloat16)


# 1 row takes the single-kernel path; 2..16 rows take the tiled path (R=4 at M=4).
@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8, 16])
@torch.inference_mode()
def test_hc_boundary_matches_combine_then_mix(rows: int):
    gen = torch.Generator(device="cuda").manual_seed(500 + rows)
    prev, cur = _make_stage(gen), _make_stage(gen)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    block_out = torch.randn(
        (rows, 2048), dtype=torch.bfloat16, device="cuda", generator=gen
    )

    _, _, prev_normed, gate = hc_boundary_sm90(
        residual, prev["norm_w"], prev["down"], prev["up"], prev["inject"], EPS
    )
    ref_gate = prev_normed.float() @ prev["inject"].float().T
    torch.testing.assert_close(gate, ref_gate, atol=2e-2, rtol=1e-3)

    mixed, combined, normed, cur_gate = hc_boundary_sm90(
        residual,
        cur["norm_w"],
        cur["down"],
        cur["up"],
        cur["inject"],
        EPS,
        combine=(block_out, gate),
    )
    ref_combined = hc_combine(block_out, residual, prev_normed, prev["inject"], 4, 2048)
    # Gate dot reduction order differs from hc_combine: within one BF16 ULP.
    torch.testing.assert_close(combined, ref_combined, atol=1.6e-2, rtol=8e-3)
    ref_mixed, ref_normed = hc_norm_mix_sm90(
        combined, cur["norm_w"], cur["down"], cur["up"], EPS
    )
    assert torch.equal(normed, ref_normed)
    torch.testing.assert_close(mixed, ref_mixed, atol=1.6e-2, rtol=8e-3)
    torch.testing.assert_close(
        mixed, _ref_mix(normed, cur["down"], cur["up"]), atol=1.6e-2, rtol=8e-3
    )
    assert torch.equal(hc_mix_sm90(normed, cur["down"], cur["up"]), mixed)

    # Standalone deferred combine gives the exact same bits.
    assert torch.equal(hc_boundary_apply_sm90(block_out, residual, gate), combined)

    again = hc_boundary_sm90(
        residual,
        cur["norm_w"],
        cur["down"],
        cur["up"],
        cur["inject"],
        EPS,
        combine=(block_out, gate),
    )
    assert torch.equal(again[0], mixed)
    assert torch.equal(again[3], cur_gate)

    # A row's result must not depend on the batch it rides in.
    if rows >= 2:
        alone = hc_boundary_sm90(
            residual[:2],
            cur["norm_w"],
            cur["down"],
            cur["up"],
            cur["inject"],
            EPS,
            combine=(block_out[:2], gate[:2]),
        )
        for got, want in zip(alone, (mixed, combined, normed, cur_gate)):
            assert torch.equal(got, want[:2])


@pytest.mark.parametrize("rows", [17, 64, 320, 904, 2048])
@torch.inference_mode()
def test_hc_combine_norm_matches_combine_then_norm(rows: int):
    gen = torch.Generator(device="cuda").manual_seed(900 + rows)
    prev, cur = _make_stage(gen), _make_stage(gen)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    normed_prev = _ref_grouped_gemma_rmsnorm(residual, prev["norm_w"], EPS)
    block_out = torch.randn(
        (rows, 2048), dtype=torch.bfloat16, device="cuda", generator=gen
    )

    combined, normalized = hc_combine_norm_sm90(
        block_out, residual, normed_prev, prev["inject"], cur["norm_w"], EPS
    )
    ref_combined = hc_combine(block_out, residual, normed_prev, prev["inject"], 4, 2048)
    ref_normalized = _ref_grouped_gemma_rmsnorm(ref_combined, cur["norm_w"], EPS)
    torch.testing.assert_close(combined, ref_combined, atol=1.6e-2, rtol=8e-3)
    torch.testing.assert_close(normalized, ref_normalized, atol=2e-2, rtol=1e-2)

    again_combined, again_normalized = hc_combine_norm_sm90(
        block_out, residual, normed_prev, prev["inject"], cur["norm_w"], EPS
    )
    assert torch.equal(again_combined, combined)
    assert torch.equal(again_normalized, normalized)


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@torch.inference_mode()
def test_hc_boundary_cuda_graph(rows: int):
    gen = torch.Generator(device="cuda").manual_seed(600 + rows)
    st = _make_stage(gen)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    block_out = torch.randn(
        (rows, 2048), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    gate = torch.randn((rows, 4), dtype=torch.float32, device="cuda", generator=gen)
    args = (residual, st["norm_w"], st["down"], st["up"], st["inject"], EPS)
    expected = hc_boundary_sm90(*args, combine=(block_out, gate))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = hc_boundary_sm90(*args, combine=(block_out, gate))
    g.replay()
    for got, want in zip(captured, expected):
        assert torch.equal(got, want)


@torch.inference_mode()
def test_hc_combine_norm_cuda_graph():
    rows = 64
    gen = torch.Generator(device="cuda").manual_seed(650)
    st = _make_stage(gen)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    normed_prev = _ref_grouped_gemma_rmsnorm(residual, st["norm_w"], EPS)
    block_out = torch.randn(
        (rows, 2048), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    args = (block_out, residual, normed_prev, st["inject"], st["norm_w"], EPS)
    expected = hc_combine_norm_sm90(*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = hc_combine_norm_sm90(*args)
    g.replay()
    for got, want in zip(captured, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("rows", [1, 2, 8])
@torch.inference_mode()
def test_hc_boundary_in_place_combine_matches_separate_output(rows: int):
    """x_out aliasing x must not apply the residual update twice."""
    gen = torch.Generator(device="cuda").manual_seed(700 + rows)
    st = _make_stage(gen)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    block_out = torch.randn(
        (rows, 2048), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    gate = torch.randn((rows, 4), dtype=torch.float32, device="cuda", generator=gen)
    args = (st["norm_w"], st["down"], st["up"], st["inject"], EPS)
    expected = hc_boundary_sm90(residual, *args, combine=(block_out, gate))
    in_place = residual.clone()
    got = hc_boundary_sm90(in_place, *args, combine=(block_out, gate), x_out=in_place)
    assert got[1] is in_place
    for g, want in zip(got, expected):
        assert torch.equal(g, want)


@pytest.mark.parametrize("rows", [1, 4])
@torch.inference_mode()
def test_sm90_gate_combine_falls_back_for_non_bf16_or_strided_outputs(rows: int):
    from sglang.srt.layers.hyperconnection import _apply_sm90_gate

    gen = torch.Generator(device="cuda").manual_seed(800 + rows)
    residual = torch.randn(
        (rows, 8192), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    wide = torch.randn((rows, 4096), dtype=torch.bfloat16, device="cuda", generator=gen)
    block_out = wide[:, ::2]
    gate = torch.randn((rows, 4), dtype=torch.float32, device="cuda", generator=gen)
    expected = hc_boundary_apply_sm90(block_out.contiguous(), residual, gate)
    assert not block_out.is_contiguous()
    assert torch.equal(_apply_sm90_gate(block_out, residual, gate), expected)
    fp32 = _apply_sm90_gate(block_out.float(), residual, gate)
    assert fp32.dtype == torch.bfloat16
    torch.testing.assert_close(fp32, expected, atol=1.6e-2, rtol=8e-3)
    out = torch.empty_like(residual)
    assert _apply_sm90_gate(block_out.float(), residual, gate, out) is out
    assert torch.equal(out, fp32)


def test_sm90_gate_follows_attention_tp_slicing(monkeypatch):
    """The fused gate must survive the attention-TP row slice of the residual."""
    from types import SimpleNamespace

    from sglang.srt.layers.hyperconnection import _SM90Gate
    from sglang.srt.layers.layer_boundary.residual import gated

    monkeypatch.setattr(
        gated, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=1, attn_tp_size=2)
    )
    state = gated.GatedResidualState(
        expand=None, attn_mix=None, ffn_mix=None, attn_combine=None, ffn_combine=None
    )
    dots = torch.arange(16.0).view(4, 4)
    state.normed = torch.zeros(4, 8)
    state.gate_partials = _SM90Gate(dots)
    residual = state.slice_residual_attn_tp(torch.zeros(4, 8))
    assert residual.shape[0] == 2
    assert isinstance(state.gate_partials, _SM90Gate)
    assert torch.equal(state.gate_partials.dots, dots[2:])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
