"""Exercise the tiny GEMV's native alignment checks, bypassing Python dispatch."""

import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-large")


def _offset_tensor(shape, offset):
    size = shape[0] * shape[1]
    return torch.randn(size + offset, device="cuda", dtype=torch.bfloat16)[
        offset:
    ].view(shape)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "The production tiny GEMV path requires SM90",
)
class TestTinyGemvNativeAlignment(CustomTestCase):
    @torch.inference_mode()
    def test_aligned_direct_calls(self):
        from sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv import hopper_bf16_tiny_gemv

        torch.manual_seed(0)
        for m in (1, 4):
            # An aligned nonzero storage offset must remain legal.
            for offset in (0, 8):
                with self.subTest(m=m, offset=offset):
                    x = _offset_tensor((m, 1024), offset)
                    w = _offset_tensor((32, 1024), offset)
                    self.assertEqual(x.data_ptr() % 16, 0)
                    self.assertEqual(w.data_ptr() % 16, 0)
                    result = hopper_bf16_tiny_gemv(x, w)
                    torch.cuda.synchronize()
                    ref = F.linear(x.float(), w.float())
                    torch.testing.assert_close(
                        result.float(), ref, rtol=1e-2, atol=1e-2
                    )

    @torch.inference_mode()
    def test_direct_calls_reject_misaligned_operands(self):
        from sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv import hopper_bf16_tiny_gemv

        for m in (1, 4):
            for operand in ("x", "weight"):
                for offset in (1, 7):
                    with self.subTest(m=m, operand=operand, offset=offset):
                        x = _offset_tensor((m, 1024), offset if operand == "x" else 0)
                        w = _offset_tensor(
                            (32, 1024), offset if operand == "weight" else 0
                        )
                        self.assertTrue(x.is_contiguous() and w.is_contiguous())
                        view = x if operand == "x" else w
                        self.assertEqual(view.data_ptr() % 16, offset * 2)
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "Tensor data pointer is not aligned to 16 bytes",
                        ):
                            hopper_bf16_tiny_gemv(x, w)
                        # A host rejection must not leave a failed CUDA launch behind.
                        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
