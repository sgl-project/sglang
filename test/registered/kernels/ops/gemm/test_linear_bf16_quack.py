"""QuACK BF16 NT backend call, on GPUs CI has.

``linear_bf16_quack`` is dispatched only on SM120 (test_sm120_bf16_linear.py),
but its ``gemm(..., out=)`` call is arch-independent, so SM90 / SM100 runners
catch a quack-kernels interface break (e.g. the removed ``gemm_out``).
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.sm120_bf16 import linear_bf16_quack
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)):
    pytest.skip("SM90 or SM100 required", allow_module_level=True)


@torch.inference_mode()
def test_matches_linear():
    # One small shape: tuned=True autotunes each new shape (about a minute on B200).
    m, n, k = 224, 512, 256
    torch.manual_seed(42)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=x.dtype) / k**0.5
    actual = linear_bf16_quack(x, w)
    assert actual.shape == (m, n) and actual.dtype == torch.bfloat16
    assert_error_no_worse_than_reference(
        reference_fp64=F.linear(x.double(), w.double()),
        baseline=F.linear(x, w),
        candidate=actual,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
