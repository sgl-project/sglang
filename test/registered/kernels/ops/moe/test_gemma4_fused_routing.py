"""Correctness tests for ``gemma4_fused_routing``.

Compares the Triton-fused routing kernel against the original SGLang
``Gemma4MoE.routing_function`` reference (softmax-of-topk * per_expert_scale).
Run with::

    pytest test/registered/kernels/ops/moe/test_gemma4_fused_routing.py -v

Requires a CUDA-capable GPU; skips otherwise.
"""

from __future__ import annotations

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=8, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="gemma4_fused_routing is a CUDA-only Triton kernel",
)


@pytest.fixture(scope="module")
def fused_routing():
    from sglang.kernels.ops.moe.gemma4_routing import gemma4_fused_routing

    return gemma4_fused_routing


def _reference(gating_output: torch.Tensor, per_expert_scale: torch.Tensor, topk: int):
    """The previous (now fallback) torch routing function from gemma4_causal.py."""
    topk_logits, topk_ids = torch.topk(gating_output, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_logits, dim=-1)
    topk_weights = topk_weights * per_expert_scale[topk_ids].to(topk_weights.dtype)
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("T", [1, 7, 64, 128, 1024])
@pytest.mark.parametrize("E,K", [(128, 8), (64, 4), (256, 8)])
def test_matches_reference(fused_routing, dtype, T, E, K):
    torch.manual_seed(0)
    g = torch.randn(T, E, dtype=dtype, device="cuda")
    s = torch.rand(E, dtype=dtype, device="cuda") * 2.0

    ref_w, ref_i = _reference(g, s, K)
    out_w, out_i = fused_routing(g, s, K)

    assert out_w.dtype == torch.float32
    assert out_i.dtype == torch.int32
    assert out_w.shape == (T, K)
    assert out_i.shape == (T, K)

    # The fused kernel does softmax in fp32 while the torch fallback uses the
    # input dtype, so tolerances are set to roughly the input-dtype eps.
    if dtype == torch.bfloat16:
        atol, rtol = 5e-3, 5e-3
    elif dtype == torch.float16:
        atol, rtol = 1e-3, 1e-3
    else:
        atol, rtol = 1e-5, 1e-5

    if (out_i != ref_i).any():
        # Tie-break order may differ; require the same top-K set and weight sum.
        ref_set = ref_i.sort(dim=-1).values
        out_set = out_i.sort(dim=-1).values
        assert torch.equal(out_set, ref_set), (
            "fused routing picked a different top-K set than reference"
        )
        torch.testing.assert_close(
            out_w.sum(dim=-1).to(torch.float32),
            ref_w.sum(dim=-1).to(torch.float32),
            atol=atol,
            rtol=rtol,
        )
    else:
        torch.testing.assert_close(out_w, ref_w, atol=atol, rtol=rtol)


def test_zero_tokens(fused_routing):
    g = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    s = torch.ones(128, dtype=torch.bfloat16, device="cuda")
    w, i = fused_routing(g, s, 8)
    assert w.shape == (0, 8) and i.shape == (0, 8)
    assert w.dtype == torch.float32 and i.dtype == torch.int32


def test_scale_applied(fused_routing):
    """Weights must include per_expert_scale[topk_ids]."""
    torch.manual_seed(1)
    T, E, K = 4, 128, 8
    g = torch.randn(T, E, dtype=torch.bfloat16, device="cuda")
    s = torch.rand(E, dtype=torch.bfloat16, device="cuda") * 3.0

    out_w, out_i = fused_routing(g, s, K)
    ref_w, ref_i = _reference(g, s, K)
    torch.testing.assert_close(out_w, ref_w, atol=5e-3, rtol=5e-3)
    assert torch.equal(out_i, ref_i)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "E,K",
    [
        (2, 1),
        (3, 3),
        (100, 6),
        (128, 1),
        (128, 16),
        (128, 32),
        (300, 5),
        (512, 8),
        (1024, 8),
    ],
)
def test_edge_shapes_and_tie_breaking(fused_routing, dtype, E, K):
    """Exact tie-breaking (lowest expert id wins) and non-pow2 / large-E / large-K shapes."""
    import triton

    from sglang.kernels.ops.moe.gemma4_routing import _gemma4_routing_kernel

    torch.manual_seed(7)
    T = 8
    g = torch.randn(T, E, dtype=dtype, device="cuda")
    # Row 0: all ties at +0.0 with a -0.0 in the middle (+0.0 must precede -0.0).
    g[0, :] = 0.0
    if E > 2:
        g[0, 1] = -0.0
    # Row 1: all ties at a negative constant.
    g[1, :] = -2.5
    # Row 2: all -inf.
    g[2, :] = float("-inf")
    # Row 3: +inf ties at non-zero indices.
    if E > 3:
        g[3, 2] = float("inf")
        g[3, E - 1] = float("inf")
    s = torch.rand(E, dtype=dtype, device="cuda") * 2.0

    out_w, out_i = fused_routing(g, s, K)

    # Compare directly against the full-sort kernel for exact tie-break and fp32 parity.
    sort_w = torch.empty((T, K), dtype=torch.float32, device="cuda")
    sort_i = torch.empty((T, K), dtype=torch.int32, device="cuda")
    _gemma4_routing_kernel[(T,)](
        g, s, sort_w, sort_i, g.stride(0), E, K, triton.next_power_of_2(E), num_warps=1
    )

    assert torch.equal(out_i, sort_i), (
        f"tie-break mismatch for dtype={dtype}, E={E}, K={K}"
    )
    torch.testing.assert_close(out_w, sort_w, atol=1e-6, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_exhaustive_16bit_ordering_matches_sort(fused_routing, dtype):
    """Every finite/inf 16-bit value sorts identically under int32 packing and int64 sort."""
    from sglang.kernels.ops.moe.gemma4_routing import _gemma4_routing_kernel

    all_u16 = torch.arange(0, 65536, dtype=torch.int32, device="cuda").to(torch.int16)
    vals = all_u16.view(dtype)
    # Replace NaNs with finite values so both paths compare the full non-NaN 16-bit domain.
    vals = torch.where(torch.isnan(vals), torch.zeros_like(vals), vals)
    torch.manual_seed(0)
    g = vals[torch.randperm(65536, device="cuda")].view(512, 128).contiguous()
    s = torch.ones(128, dtype=dtype, device="cuda")

    out_w, out_i = fused_routing(g, s, 8)
    sort_w = torch.empty_like(out_w)
    sort_i = torch.empty_like(out_i)
    _gemma4_routing_kernel[(512,)](g, s, sort_w, sort_i, 128, 128, 8, 128, num_warps=1)

    assert torch.equal(out_i, sort_i)
    torch.testing.assert_close(out_w, sort_w, atol=1e-6, rtol=1e-6, equal_nan=True)


def test_cuda_graph_capture_and_replay(fused_routing):
    """Kernel captures and replays cleanly inside a CUDA graph."""
    torch.manual_seed(9)
    g = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda")
    s = torch.rand(128, dtype=torch.bfloat16, device="cuda") * 2.0

    # Warmup
    fused_routing(g, s, 8)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_w, out_i = fused_routing(g, s, 8)
    g.copy_(torch.randn_like(g))
    expected_w, expected_i = fused_routing(g, s, 8)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_i, expected_i)
    assert torch.equal(out_w, expected_w)


def test_zero_topk_single_expert_and_mixed_dtypes(fused_routing):
    """Covers topk=0, E=1/K=1 (16-bit), mixed scale dtype, and non-contiguous input."""
    # topk == 0 early return
    g0 = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    s0 = torch.ones(128, dtype=torch.bfloat16, device="cuda")
    w0, i0 = fused_routing(g0, s0, 0)
    assert w0.shape == (4, 0) and i0.shape == (4, 0)
    assert w0.dtype == torch.float32 and i0.dtype == torch.int32

    # E=1, K=1 (16-bit iterative path)
    for dt in (torch.bfloat16, torch.float16):
        g1 = torch.randn(4, 1, dtype=dt, device="cuda")
        s1 = torch.tensor([1.5], dtype=dt, device="cuda")
        w1, i1 = fused_routing(g1, s1, 1)
        assert torch.equal(i1, torch.zeros((4, 1), dtype=torch.int32, device="cuda"))
        torch.testing.assert_close(
            w1, torch.full((4, 1), 1.5, dtype=torch.float32, device="cuda")
        )

    # Mixed bf16 logits + fp32 per_expert_scale + non-contiguous strided slice
    from sglang.kernels.ops.moe.gemma4_routing import _gemma4_routing_kernel

    torch.manual_seed(11)
    base = torch.randn(16, 256, dtype=torch.bfloat16, device="cuda")
    g_nc = base[::2, :128]
    assert not g_nc.is_contiguous()
    s_f32 = torch.rand(128, dtype=torch.float32, device="cuda") * 2.0
    out_w, out_i = fused_routing(g_nc, s_f32, 8)
    sort_w = torch.empty_like(out_w)
    sort_i = torch.empty_like(out_i)
    g_c = g_nc.contiguous()
    _gemma4_routing_kernel[(8,)](
        g_c, s_f32, sort_w, sort_i, 128, 128, 8, 128, num_warps=1
    )
    assert torch.equal(out_i, sort_i)
    torch.testing.assert_close(out_w, sort_w, atol=1e-6, rtol=1e-6)
    ref_w, ref_i = _reference(g_nc, s_f32, 8)
    assert torch.equal(out_i.sort(dim=-1).values, ref_i.sort(dim=-1).values)
    torch.testing.assert_close(
        out_w.sum(dim=-1), ref_w.sum(dim=-1), atol=5e-3, rtol=5e-3
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
