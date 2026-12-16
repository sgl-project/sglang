import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import hc_combine
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

HC_COUNT = 4
HIDDEN_SIZE = 2560


def _reference_hc_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Eager reference mirroring ``GatedResidual._combine_compute``;
    ``compute_dtype=torch.float64`` is the near-exact reference."""
    R = residual.to(compute_dtype).unflatten(-1, (hc, hs))
    gates = 2 * torch.sigmoid(
        F.linear(normed_residual.to(compute_dtype), inject_weight.to(compute_dtype))
        / hc
    )
    injection = block_output.to(compute_dtype).unsqueeze(-2) * gates.unsqueeze(-1)
    return (R + injection).flatten(-2)


def _make_inputs(
    num_tokens: int, dtype: torch.dtype, hc: int = HC_COUNT, hs: int = HIDDEN_SIZE
):
    torch.manual_seed(0)
    block_output = torch.randn(num_tokens, hs, dtype=dtype, device="cuda")
    residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    normed_residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    inject_weight = torch.randn(hc, hc * hs, dtype=dtype, device="cuda") * 0.02
    return block_output, residual, normed_residual, inject_weight


# Worst case over M in {1, 7, 128, 8192} against the fp64 reference on B300 (sm103):
# bf16 max rel err 7.8e-3 (1 ulp at a binade edge), fp16 below 1e-3 (1 ulp = 9.8e-4);
# the residual is fp32 reordering flipping the final rounding.
_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=1e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 8192])
def test_hc_combine_correctness(dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype
    )

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hc_combine_out_param(dtype):
    block_output, residual, normed_residual, inject_weight = _make_inputs(64, dtype)
    out = torch.empty_like(residual)

    result = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        out=out,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected, **_TOLERANCES[dtype])


def test_hc_combine_3d_input():
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(32, dtype)
    block_output = block_output.reshape(4, 8, HIDDEN_SIZE)
    residual = residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)
    normed_residual = normed_residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert out.shape == residual.shape
    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hs", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [33, 64, 512])
def test_hc_early_gate_exact_matches_hc_combine_bitwise(dtype, hs, num_tokens):
    from sglang.kernels.ops.elementwise.hc_early_gate_exact import (
        hc_combine_apply_exact,
        hc_inject_gate_exact,
    )

    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hc=HC_COUNT, hs=hs
    )
    want = hc_combine(
        block_output, residual, normed_residual, inject_weight, HC_COUNT, hs
    )
    gates = hc_inject_gate_exact(normed_residual, inject_weight)
    got = hc_combine_apply_exact(block_output, residual, gates, HC_COUNT, hs)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
def test_hc_early_gate_exact_unaligned_ptr_and_mutated_cuda_graph():
    from sglang.kernels.ops.elementwise.hc_early_gate_exact import (
        hc_combine_apply_exact,
        hc_inject_gate_exact,
    )

    hs, rows = 2048, 64
    torch.manual_seed(7)
    # 1-element flat-view offset forces data_ptr() % 32 == 2 (not 16B/32B aligned).
    y_buf = torch.randn(rows * hs + 1, dtype=torch.bfloat16, device="cuda")
    r_buf = torch.randn(rows * HC_COUNT * hs + 1, dtype=torch.bfloat16, device="cuda")
    n_buf = torch.randn(rows * HC_COUNT * hs + 1, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(HC_COUNT, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda") * 0.02
    y = y_buf[1:].view(rows, hs)
    r = r_buf[1:].view(rows, HC_COUNT * hs)
    n = n_buf[1:].view(rows, HC_COUNT * hs)
    assert y.data_ptr() % 32 == 2 and r.data_ptr() % 32 == 2 and n.data_ptr() % 32 == 2

    # Capture aligned clones so stock hc_combine (unprotected 16B AlignedVector loads)
    # receives aligned reference inputs while hc_early_gate_exact handles data_ptr % 32 == 2.
    yc, rc, nc = y.clone(), r.clone(), n.clone()
    warm_g = hc_inject_gate_exact(n, w)
    warm_o = hc_combine_apply_exact(y, r, warm_g, HC_COUNT, hs)
    want0 = hc_combine(yc, rc, nc, w, HC_COUNT, hs)
    assert torch.equal(warm_o.view(torch.int16), want0.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gates = hc_inject_gate_exact(nc, w)
        out = hc_combine_apply_exact(yc, rc, gates, HC_COUNT, hs)
    for seed in (11, 13):
        torch.manual_seed(seed)
        yc.normal_()
        rc.normal_()
        nc.normal_()
        want = hc_combine(yc, rc, nc, w, HC_COUNT, hs)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
def test_gated_residual_early_gate_integration():
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        GroupedGemmaRMSNorm,
        HyperConnectionConfig,
        _EarlyExactGate,
    )

    hs = 2048
    cfg = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=hs,
        params_dtype=torch.bfloat16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).cuda().to(torch.bfloat16)
    next_norm = (
        GroupedGemmaRMSNorm(HC_COUNT * hs, group_size=hs).cuda().to(torch.bfloat16)
    )

    # M=32 stays below the M>32 threshold (no _EarlyExactGate).
    x32 = torch.randn(32, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda")
    _, res32 = hc.mix(x32)
    assert not isinstance(res32[2], _EarlyExactGate)

    # M=33 activates _EarlyExactGate and matches hc_combine bit-for-bit across
    # combine(), combine_and_normalize(), non-contiguous block_output, and 3D views.
    x33 = torch.randn(33, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda")
    x33_normed = hc.hc_norm(x33)
    _, res33 = hc.mix(x33)
    assert isinstance(res33[2], _EarlyExactGate)

    y33 = torch.randn(33, hs, dtype=torch.bfloat16, device="cuda")
    want33 = hc_combine(
        y33, x33, x33_normed, hc.block_inject_weight.weight, HC_COUNT, hs
    )
    got33 = hc.combine(y33, res33)
    assert torch.equal(got33.view(torch.int16), want33.view(torch.int16))

    got33_cn, prep = hc.combine_and_normalize(y33, res33, next_norm)
    assert prep is None
    assert torch.equal(got33_cn.view(torch.int16), want33.view(torch.int16))

    # Non-contiguous block_output retains exact CUDA parity.
    y33_nc = y33.t().contiguous().t()
    assert not y33_nc.is_contiguous()
    got33_nc = hc.combine(y33_nc, res33)
    assert torch.equal(got33_nc.view(torch.int16), want33.view(torch.int16))

    # 3D view [33, 1, H] flattens cleanly without broadcast corruption.
    res33_3d = (res33[0].unsqueeze(1), res33[1].unsqueeze(1), res33[2])
    got33_3d = hc.combine(y33.unsqueeze(1), res33_3d)
    assert got33_3d.shape == (33, 1, HC_COUNT * hs)
    assert torch.equal(got33_3d.squeeze(1).view(torch.int16), want33.view(torch.int16))

    # Empty TP shard (M=0) returns empty residual cleanly.
    empty_gate = res33[2].tensor_split(40)[-1]
    empty_r = x33[:0]
    empty_y = y33[:0]
    out_empty = hc.combine(empty_y, (empty_r, empty_r, empty_gate))
    assert out_empty.shape == (0, HC_COUNT * hs)
    assert out_empty.dtype == torch.bfloat16

    # Under torch.compile, skip early-gate capture cleanly.
    from unittest.mock import patch

    with patch("torch.compiler.is_compiling", return_value=True):
        _, res_compiled = hc.mix(x33)
    assert not isinstance(res_compiled[2], _EarlyExactGate)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
