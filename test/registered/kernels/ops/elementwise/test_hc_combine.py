import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import (
    hc_combine,
    hc_combine_gemma_rmsnorm,
)
from sglang.srt.utils import is_hip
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


@pytest.mark.parametrize("num_tokens", [1, 9, 32, 33])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hc_combine_hidden_2048(dtype, num_tokens):
    inputs = _make_inputs(num_tokens, dtype, hs=2048)
    expected = _reference_hc_combine(
        *inputs, HC_COUNT, 2048, compute_dtype=torch.float64
    ).to(dtype)
    result = hc_combine(*inputs, HC_COUNT, 2048)
    torch.testing.assert_close(result, expected, **_TOLERANCES[dtype])

    out = torch.full_like(inputs[1], float("nan"))
    actual = hc_combine(*inputs, HC_COUNT, 2048, out=out)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, result, rtol=0, atol=0)

    # Every gate needs the entire normalized row before any branch overwrites it.
    aliased = hc_combine(*inputs, HC_COUNT, 2048, out=inputs[2])
    torch.testing.assert_close(aliased, result, rtol=0, atol=0)


def _reference_hc_combine_gemma_rmsnorm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        hc,
        hs,
        compute_dtype=compute_dtype,
    ).to(residual.dtype)
    x = combined.to(compute_dtype).unflatten(-1, (hc, hs))
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    nw = norm_weight.to(compute_dtype).view(1, hc, hs)
    normed = (x * inv_rms * (1.0 + nw)).flatten(-2).to(residual.dtype)
    return combined, normed


@pytest.mark.skipif(is_hip(), reason="CUDA-only fused combine+norm JIT kernel")
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 128])
def test_hc_combine_gemma_rmsnorm_correctness(hidden_size, dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hs=hidden_size
    )
    norm_weight = torch.randn(HC_COUNT * hidden_size, dtype=dtype, device="cuda") * 0.02
    eps = 1e-6

    out, normed = hc_combine_gemma_rmsnorm(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        eps,
        HC_COUNT,
        hidden_size,
    )
    expected_out, expected_normed = _reference_hc_combine_gemma_rmsnorm(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        eps,
        HC_COUNT,
        hidden_size,
    )
    torch.testing.assert_close(out, expected_out, **_TOLERANCES[dtype])
    torch.testing.assert_close(normed, expected_normed, **_TOLERANCES[dtype])


@pytest.mark.skipif(is_hip(), reason="CUDA-only fused combine+norm JIT kernel")
def test_hc_combine_gemma_rmsnorm_3d_and_long_prefill():
    dtype = torch.bfloat16
    hs = 512
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        12, dtype, hs=hs
    )
    norm_weight = torch.randn(HC_COUNT * hs, dtype=dtype, device="cuda") * 0.02
    out3, norm3 = hc_combine_gemma_rmsnorm(
        block_output.reshape(3, 4, hs),
        residual.reshape(3, 4, HC_COUNT * hs),
        normed_residual.reshape(3, 4, HC_COUNT * hs),
        inject_weight,
        norm_weight,
        1e-6,
        HC_COUNT,
        hs,
    )
    assert out3.shape == (3, 4, HC_COUNT * hs)
    assert norm3.shape == (3, 4, HC_COUNT * hs)
    exp_out, exp_norm = _reference_hc_combine_gemma_rmsnorm(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        1e-6,
        HC_COUNT,
        hs,
    )
    torch.testing.assert_close(
        out3.reshape(-1, HC_COUNT * hs), exp_out, **_TOLERANCES[dtype]
    )
    torch.testing.assert_close(
        norm3.reshape(-1, HC_COUNT * hs), exp_norm, **_TOLERANCES[dtype]
    )

    # Verify grid.x handles long prefills >= 65536 rows without 16-bit grid.y overflow.
    long_m = 65536
    y_long, r_long, n_long, w_in = _make_inputs(long_m, dtype, hs=hs)
    out_long, norm_long = hc_combine_gemma_rmsnorm(
        y_long, r_long, n_long, w_in, norm_weight, 1e-6, HC_COUNT, hs
    )
    assert out_long.shape == (long_m, HC_COUNT * hs)
    assert norm_long.shape == (long_m, HC_COUNT * hs)
    tail_out, tail_norm = _reference_hc_combine_gemma_rmsnorm(
        y_long[-4:], r_long[-4:], n_long[-4:], w_in, norm_weight, 1e-6, HC_COUNT, hs
    )
    torch.testing.assert_close(out_long[-4:], tail_out, **_TOLERANCES[dtype])
    torch.testing.assert_close(norm_long[-4:], tail_norm, **_TOLERANCES[dtype])


@pytest.mark.skipif(is_hip(), reason="CUDA-only fused combine+norm JIT kernel")
def test_hc_combine_gemma_rmsnorm_input_validation():
    from sglang.kernels.ops.elementwise.hc_combine import (
        _jit_hc_combine_gemma_rmsnorm_module,
    )

    y, r, n, w_in = _make_inputs(4, torch.bfloat16, hs=512)
    w_nm = torch.zeros(HC_COUNT * 512, dtype=torch.bfloat16, device="cuda")
    for bad_eps in (
        0.0,
        -1e-6,
        1e-45,
        1e-50,
        1e308,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ):
        with pytest.raises(ValueError, match="eps"):
            hc_combine_gemma_rmsnorm(y, r, n, w_in, w_nm, bad_eps, HC_COUNT, 512)
    for bad_hc in (0, -1, 65536, True):
        with pytest.raises(ValueError, match="hc_count"):
            hc_combine_gemma_rmsnorm(y, r, n, w_in, w_nm, 1e-6, bad_hc, 512)
    with pytest.raises(RuntimeError, match="Unsupported dtype"):
        _jit_hc_combine_gemma_rmsnorm_module(4, 2560, torch.float32)
    with pytest.raises(RuntimeError, match="multiple of 512"):
        _jit_hc_combine_gemma_rmsnorm_module(4, 256, torch.bfloat16)


@pytest.mark.skipif(is_hip(), reason="CUDA-only SM120 dispatch path")
def test_gated_residual_combine_and_normalize_sm120_dispatch():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        GroupedGemmaRMSNorm,
        HyperConnectionConfig,
    )

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=512,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    gr = GatedResidual(cfg, use_mix=False, use_combine=True).cuda()
    assert gr._sm120_combine_norm_ok
    next_norm = (
        GroupedGemmaRMSNorm(4 * 512, eps=1e-6, group_size=512).to(torch.bfloat16).cuda()
    )
    wrong_norm = (
        GroupedGemmaRMSNorm(4 * 512, eps=1e-6, group_size=256).to(torch.bfloat16).cuda()
    )

    torch.manual_seed(1)
    y = torch.randn(8, 512, dtype=torch.bfloat16, device="cuda")
    r = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")
    n = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")

    out, normed = gr.combine_and_normalize(y, (r, n, None), next_norm)
    assert normed is not None
    exp_out, exp_norm = _reference_hc_combine_gemma_rmsnorm(
        y,
        r,
        n,
        gr.block_inject_weight.weight,
        next_norm.weight,
        next_norm.variance_epsilon,
        4,
        512,
    )
    torch.testing.assert_close(out, exp_out, **_TOLERANCES[torch.bfloat16])
    torch.testing.assert_close(normed, exp_norm, **_TOLERANCES[torch.bfloat16])

    # Fallback guards return prepared_norm=None.
    with set_batch_invariant_mode(True):
        _, fb_bi = gr.combine_and_normalize(y, (r, n, None), next_norm)
        assert fb_bi is None
    _, fb_none = gr.combine_and_normalize(y, (r, n, None), None)
    assert fb_none is None
    _, fb_grp = gr.combine_and_normalize(y, (r, n, None), wrong_norm)
    assert fb_grp is None
    _, fb_empty = gr.combine_and_normalize(y[:0], (r[:0], n[:0], None), next_norm)
    assert fb_empty is None
    out_strided, fb_strided = gr.combine_and_normalize(
        y.t().contiguous().t(), (r, n, None), next_norm
    )
    assert fb_strided is None
    torch.testing.assert_close(out_strided, exp_out, **_TOLERANCES[torch.bfloat16])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
