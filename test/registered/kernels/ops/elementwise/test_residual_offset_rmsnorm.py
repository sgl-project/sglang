# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
    residual_offset_rmsnorm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="needs CUDA"
)


@torch.inference_mode()
@pytest.mark.parametrize("has_delta", [True, False])
@pytest.mark.parametrize(
    "rows,hidden", [(0, 2560), (1, 2560), (4096, 2560), (50, 1024)]
)
def test_matches_fp64(rows, hidden, has_delta):
    torch.manual_seed(42)
    residual = torch.randn(rows, hidden, device="cuda") * 5
    delta = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden, device="cuda") * 0.2
    want = residual.clone() + delta.float() if has_delta else residual.clone()
    out = residual_offset_rmsnorm(residual, delta if has_delta else None, weight, 1e-6)

    assert torch.equal(residual, want)
    ref = want.double()
    ref = (
        ref
        * (ref.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        * (1 + weight.double())
    )
    assert out.dtype == torch.bfloat16
    # Half a BF16 ulp plus the FP32 rounding of the norm.
    torch.testing.assert_close(out.double(), ref, rtol=2**-8 + 1e-5, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
