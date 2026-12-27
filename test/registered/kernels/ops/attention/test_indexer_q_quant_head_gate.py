import sys

import pytest
import torch

from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("tokens", [0, 1, 17, 1024])
@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
def test_quant_head_gate_matches_bf16_reference(tokens, scale_fmt):
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate

    torch.manual_seed(42)
    heads, width = 32, 128
    query = torch.randn(tokens, heads, width, device="cuda", dtype=torch.bfloat16)
    # Merged projection slices need not have a contiguous row stride.
    gate = torch.randn(tokens, 160, device="cuda", dtype=torch.bfloat16)[:, 128:]
    if tokens:
        query[0, 0] = 0
        query[0, 1] *= 1e-6
    actual_q, actual_w = indexer_q_quant_head_gate(query, gate, width**-0.5, scale_fmt)
    if not tokens:
        assert actual_q.shape == query.shape
        assert actual_w.shape == (0, heads, 1)
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_q, actual_w = indexer_q_quant_head_gate(
            query, gate, width**-0.5, scale_fmt
        )
    for factor in [1.0, -0.25]:
        query.mul_(factor)
        gate.mul_(factor)
        expected_q, scale = act_quant(query, 128, scale_fmt)
        expected_w = (gate * heads**-0.5).float().unsqueeze(-1) * scale * width**-0.5
        graph.replay()
        torch.testing.assert_close(
            actual_q.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(actual_w, expected_w, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("tokens", [0, 1, 17, 1024])
def test_head_gate_matches_bf16_reference(tokens):
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_head_gate

    torch.manual_seed(42)
    heads, width = 32, 128
    # Merged projection slices need not have a contiguous row stride.
    gate = torch.randn(tokens, 160, device="cuda", dtype=torch.bfloat16)[:, 128:]
    actual = indexer_head_gate(gate, width**-0.5)
    expected = (gate * heads**-0.5).float().unsqueeze(-1) * width**-0.5
    assert actual.shape == (tokens, heads, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("use_ssmax", [True, False])
@pytest.mark.parametrize("n_heads", [32, 8])
@pytest.mark.parametrize("tokens", [0, 1, 7, 1024])
@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
def test_quant_head_gate_fp32_gate(use_ssmax, n_heads, tokens, scale_fmt):
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate

    torch.manual_seed(42)
    width = 128
    query = torch.randn(tokens, n_heads, width, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(tokens, width + n_heads, device="cuda", dtype=torch.bfloat16)
    gate = kw[:, width:]
    positions = torch.randint(0, 262144, (tokens,), device="cuda", dtype=torch.int64)
    if tokens:
        positions[0] = 0
        query[0, 0] = 0
        query[0, 1] *= 1e-6
    log1p_pos = torch.log1p(positions.to(torch.float32))
    ssmax_s = torch.empty(n_heads, device="cuda", dtype=torch.float32).uniform_(
        0.02, 0.12
    )
    ssmax_b = torch.empty(n_heads, device="cuda", dtype=torch.float32).uniform_(
        0.6, 1.0
    )
    ssmax = (
        dict(ssmax_log1p_pos=log1p_pos, ssmax_s=ssmax_s, ssmax_b=ssmax_b)
        if use_ssmax
        else {}
    )

    actual_q, actual_w = indexer_q_quant_head_gate(
        query, gate, width**-0.5, scale_fmt, bf16_head_gate=False, **ssmax
    )
    if not tokens:
        assert actual_q.shape == query.shape
        assert actual_w.shape == (0, n_heads, 1)
        return

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_q, actual_w = indexer_q_quant_head_gate(
            query, gate, width**-0.5, scale_fmt, bf16_head_gate=False, **ssmax
        )

    for mult in [1.0, -0.25]:
        query.mul_(mult)
        gate.mul_(mult)
        expected_q, scale = act_quant(query, 128, scale_fmt)
        gate_ref = gate.float()
        if use_ssmax:
            ssmax_factor = log1p_pos.unsqueeze(-1) * ssmax_s + ssmax_b
            gate_ref = (gate_ref * ssmax_factor).to(torch.bfloat16).float()
        expected_w = (gate_ref * n_heads**-0.5).unsqueeze(-1) * scale * width**-0.5
        graph.replay()
        torch.testing.assert_close(
            actual_q.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0
        )
        # FMA on lp * s + b can flip at most 1 bf16 ULP of gate_ssmax on rare ties
        # (2**-7 relative plus fp32 multiply rounding).
        torch.testing.assert_close(actual_w, expected_w, rtol=1e-2, atol=0.0)
        rel_diff = (actual_w - expected_w).abs()
        beyond = float((rel_diff > 2e-6 * expected_w.abs()).float().mean())
        assert beyond <= 0.01, (
            f"too many elements shifted by FMA rounding: {beyond:.4%}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
def test_kpool_rotated_query_and_gate(scale_fmt):
    from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation
    from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
        kpool_rotate_quant_query_and_scale_gate,
    )

    torch.manual_seed(0)
    heads, dim = 32, 128
    softmax_scale = dim**-0.5

    def run(query, gate):
        return kpool_rotate_quant_query_and_scale_gate(
            query, gate, softmax_scale, round_scale=scale_fmt is not None
        )

    def check(query, gate, actual):
        q, weights = actual
        ref, scales = act_quant(rotate_activation(query), dim, scale_fmt)
        assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
        torch.testing.assert_close(
            weights, gate.unsqueeze(-1) * scales * softmax_scale, rtol=0, atol=0
        )

    query = torch.randn(1, heads, dim, device="cuda", dtype=torch.bfloat16)
    for x in (
        torch.zeros_like(query),
        torch.full_like(query, 1e-6),
        query.new_empty(2, heads, dim).normal_().mul_(500),
        query.new_empty(8, heads, dim).normal_(),
        query,
    ):
        gate = torch.randn(x.size(0), heads, device="cuda")
        check(x, gate, run(x, gate))

    gate = torch.randn(1, heads, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(query, gate)
    query.normal_()
    gate.normal_()
    graph.replay()
    check(query, gate, captured)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
