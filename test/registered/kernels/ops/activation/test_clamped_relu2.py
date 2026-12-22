import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=4, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(x, clamp, weights):
    if clamp is not None:
        x = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    out = torch.square(torch.relu(x))
    if weights is not None:
        out = (out.float() * weights[:, None]).to(x.dtype)
    return out


@pytest.mark.parametrize("clamp", [10.0, None])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("shape", [(1, 1000), (333, 4096), (5, 3)])
def test_clamped_relu2_matches_torch(shape, weighted, clamp):
    from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2

    torch.manual_seed(0)
    x = (torch.randn(shape, device="cuda") * 30).bfloat16()
    x[0, 0] = float("nan")  # propagates, as through torch.relu
    weights = torch.rand(shape[0], device="cuda") if weighted else None
    out = torch.empty_like(x)
    clamped_relu2(x, clamp, out, weights)
    torch.testing.assert_close(
        out, _reference(x, clamp, weights), atol=0, rtol=1e-2, equal_nan=True
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
