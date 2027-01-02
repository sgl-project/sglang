import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_per_row_quant import fp8_quant_per_row
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_gfx95_supported(), reason="DSpark fp8 draft lm_head quant on ROCm"
)

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def _reference(x):
    # models/dspark.py::_fp8_quant_per_row
    amax = x.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_(min=1e-6)
    scale = amax / FP8_MAX
    q = (x.to(torch.float32) / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale


def _check(x) -> None:
    q, scale = fp8_quant_per_row(x, FP8_DTYPE, FP8_MAX)
    q_ref, scale_ref = _reference(x)
    assert q.dtype == FP8_DTYPE and scale.shape == scale_ref.shape
    torch.testing.assert_close(scale, scale_ref, rtol=0, atol=0)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.parametrize("rows", [0, 1, 90, 512])
@pytest.mark.parametrize("k", [4096, 5120])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bitwise_torch(rows, k, dtype) -> None:
    _check(torch.randn(rows, k, dtype=dtype, device="cuda") * 3)


def test_zero_row_and_padded_stride() -> None:
    x = torch.randn(9, 6144, dtype=torch.bfloat16, device="cuda")[:, :5120]
    x[4] = 0
    _check(x)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
