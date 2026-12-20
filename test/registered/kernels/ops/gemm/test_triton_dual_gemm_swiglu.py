import unittest

import torch

from sglang.kernels.ops.activation import silu_and_mul
from sglang.kernels.ops.gemm import dual_gemm_swiglu
from sglang.kernels.spec import KernelBackend
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "Hopper prefill kernel",
)
class TestHopperDualGemmSwiGLU(CustomTestCase):
    def test_projection_rounds_before_gating_on_ragged_prefill(self):
        torch.manual_seed(42)
        opts = dict(device="cuda", dtype=torch.float16)
        weight = torch.randn(7168, 1024, **opts) * 1024**-0.5
        x = torch.randn(5107, 1024, **opts)
        expected = silu_and_mul(x @ weight.T)
        actual = dual_gemm_swiglu(x, weight, backend=KernelBackend.TRITON)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    def test_cutedsl_matches_fp32_epilogue_on_ragged_prefill(self):
        torch.manual_seed(43)
        opts = dict(device="cuda", dtype=torch.float16)
        x = torch.randn(1031, 1024, **opts)
        weight = torch.randn(7168, 1024, **opts) * 1024**-0.5
        gate, up = (x.float() @ weight.float().T).chunk(2, dim=-1)
        expected = (torch.nn.functional.silu(gate) * up).half()
        actual = dual_gemm_swiglu(x, weight, backend=KernelBackend.CUTE_DSL)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=3e-4)


if __name__ == "__main__":
    unittest.main()
