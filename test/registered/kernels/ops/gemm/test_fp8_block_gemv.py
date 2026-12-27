"""Block-FP8 GEMV and GEMM paths against a quantized fp64 reference."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="fp8_block_gemv reads DeepGEMM's SM100 UE8M0 weight layout",
)

SHAPES = [
    (2624, 6144),
    (2048, 2048),
    (4096, 2048),
    (6144, 2048),
    (8192, 2048),
    (16384, 2048),
    (6144, 4096),
    (6144, 8192),
    (6144, 16384),
    (512, 6144),
    (6144, 256),
]


def _weight(n, k, gen):
    from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0

    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    exponent = torch.randint(
        -12, -4, (-(-n // 128), k // 128), device="cuda", generator=gen
    )
    scale = torch.pow(2.0, exponent.float())
    return w, scale, transform_scale_ue8m0(scale, mn=n)


def _reference(x, w, scale):
    """fp64 x~ @ w~.T on the UE8M0-quantized activations both kernels use."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    xq, xs = sglang_per_token_group_quant_fp8(x, 128, scale_ue8m0=True)
    x_deq = xq.double() * xs.double().repeat_interleave(128, dim=1)
    n = w.shape[0]
    w_scale = scale.double().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return x_deq @ (w.double() * w_scale).T


@_requires_sm100
@pytest.mark.parametrize(
    "n,k,m",
    [(n, k, m) for n, k in SHAPES for m in (1, 2, 3, 4, 8)],
)
def test_paths_match_quantized_fp64(n, k, m):
    """Changing the GEMV cutoff must retain BF16 rounding accuracy on every row path."""
    from sglang.kernels.ops.gemm.fp8_block_gemv import (
        can_use_fp8_block_gemv,
        fp8_block_gemv,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    gen = torch.Generator(device="cuda")
    gen.manual_seed(n + k + m)
    w, scale, packed = _weight(n, k, gen)
    x = (torch.randn(m, k, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
    ref = _reference(x, w, scale)
    rounded_error = ref.to(torch.bfloat16).double() - ref
    rounding_mae = rounded_error.abs().mean().item()
    rounding_mse = rounded_error.square().mean().item()
    gemm = deepgemm_w8a8_block_fp8_linear_with_fallback(
        x, w, [128, 128], packed, act_scale_ue8m0=True
    )
    outputs = [gemm]
    if can_use_fp8_block_gemv(m, n, k):
        outputs.append(fp8_block_gemv(x, w, packed))
        again = fp8_block_gemv(x, w, packed)
    else:
        again = deepgemm_w8a8_block_fp8_linear_with_fallback(
            x, w, [128, 128], packed, act_scale_ue8m0=True
        )
    assert torch.equal(outputs[-1], again)

    for output in outputs:
        assert output.dtype == torch.bfloat16
        torch.testing.assert_close(output.double(), ref, rtol=8e-3, atol=1e-3)
        error = output.double() - ref
        mae = error.abs().mean().item()
        mse = error.square().mean().item()
        assert mae <= rounding_mae * 1.0001, (mae, rounding_mae)
        assert mse <= rounding_mse * 1.0001, (mse, rounding_mse)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
