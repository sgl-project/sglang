import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import norm_infer
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=3, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("is_rms_norm", [False, True])
def test_norm_infer_strided_out(is_rms_norm):
    x = torch.randn(7, 96, device="cuda")
    weight = torch.randn(96, device="cuda")
    bias = torch.randn(96, device="cuda")
    expected = norm_infer(x, weight, bias, 1e-5, is_rms_norm)
    # Two projections share a buffer. Only the odd columns belong to this call.
    buffer = torch.full((7, 192), -42.0, device="cuda")
    out = buffer[:, 1::2]
    result = norm_infer(x, weight, bias, 1e-5, is_rms_norm, out=out)
    assert result is out
    assert torch.all(buffer[:, ::2] == -42.0)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_norm_infer_rejects_wrong_output_shape():
    x = torch.randn(7, 96, device="cuda")
    out = torch.empty(7, 128, device="cuda")
    with pytest.raises(ValueError, match="out"):
        norm_infer(x, None, None, 1e-5, out=out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
