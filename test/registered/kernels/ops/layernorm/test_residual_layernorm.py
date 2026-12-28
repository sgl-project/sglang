import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.residual_layernorm import residual_layernorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

EPS = 1e-6


@pytest.mark.parametrize("width", [128, 1024])
@pytest.mark.parametrize("rows", [1, 5, 1200])
@pytest.mark.parametrize("has_delta", [False, True])
@torch.inference_mode()
def test_matches_fp64_reference(width, rows, has_delta):
    """The in-place residual is exact and the output is the FP64 result within one BF16 rounding."""
    torch.manual_seed(width + rows)
    residual = torch.randn(rows, width, device="cuda") * 3 + 500.0
    delta = None
    if has_delta:
        delta = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(width, device="cuda")
    bias = torch.randn(width, device="cuda")
    expected = residual + delta.float() if has_delta else residual.clone()
    reference = F.layer_norm(
        expected.double(), (width,), weight.double(), bias.double(), EPS
    )

    output = residual_layernorm(residual, delta, weight, bias, EPS)

    assert torch.equal(residual, expected)
    # Half a BF16 ulp is at most 2**-8 of the value. The rest bounds FP32 cancellation.
    tolerance = reference.abs() * 2**-8 + 1e-4
    assert ((output.double() - reference).abs() <= tolerance).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
