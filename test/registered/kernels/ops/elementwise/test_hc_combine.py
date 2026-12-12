import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import (
    hc_combine,
    hc_combine_logits,
    hc_combine_logits_norm,
)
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 128, 8243])
@pytest.mark.parametrize("strided_logits", [False, True])
@pytest.mark.parametrize("logits_fp32", [False, True])
def test_hc_combine_logits_and_norm_correctness(
    dtype, num_tokens, strided_logits, logits_fp32
):
    bo, res, norm_res, inj_w = _make_inputs(max(num_tokens, 1), dtype)
    norm_w = torch.randn(HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.1
    if num_tokens == 0:
        bo, res, norm_res = bo[:0], res[:0], norm_res[:0]
    ldtype = torch.float32 if logits_fp32 else dtype
    gl_contig = F.linear(norm_res, inj_w).to(ldtype)
    if strided_logits:
        wide = torch.randn(num_tokens, 80, dtype=ldtype, device="cuda")
        wide[:, 64 : 64 + HC_COUNT] = gl_contig
        gl = wide[:, 64 : 64 + HC_COUNT]
    else:
        gl = gl_contig
    out = hc_combine_logits(bo, res, gl, HC_COUNT, HIDDEN_SIZE)
    comb, norm = hc_combine_logits_norm(
        bo, res, gl, norm_w, 1e-6, HC_COUNT, HIDDEN_SIZE
    )
    assert (out.shape, comb.shape, norm.shape) == (res.shape,) * 3
    if num_tokens == 0:
        return
    a = 2.0 * torch.sigmoid(gl_contig.float() / HC_COUNT)
    r3 = res.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    ref_c = (r3 + bo.float().unsqueeze(-2) * a.unsqueeze(-1)).flatten(-2).to(dtype)
    cf = ref_c.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    inv_rms = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref_n = ((cf * inv_rms).flatten(-2) * (1.0 + norm_w.float())).to(dtype)
    torch.testing.assert_close(out, ref_c, **_TOLERANCES[dtype])
    torch.testing.assert_close(comb, ref_c, **_TOLERANCES[dtype])
    ntol = (
        {"atol": 2e-3, "rtol": 2e-3} if dtype == torch.float16 else _TOLERANCES[dtype]
    )
    torch.testing.assert_close(norm, ref_n, **ntol)


def test_hc_combine_logits_non_split_shape():
    torch.manual_seed(7)
    hc, hs, rows = 5, 2048, 4
    bo = torch.randn(rows, hs, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(rows, hc * hs, device="cuda", dtype=torch.bfloat16)
    gl = torch.randn(rows, hc, device="cuda", dtype=torch.bfloat16)
    out = hc_combine_logits(bo, res, gl, hc, hs)
    a = 2.0 * torch.sigmoid(gl.float() / hc)
    ref = (
        (res.float().view(rows, hc, hs) + a.unsqueeze(-1) * bo.float().unsqueeze(1))
        .view(rows, hc * hs)
        .to(torch.bfloat16)
    )
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
