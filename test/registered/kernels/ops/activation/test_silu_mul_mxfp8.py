import unittest

import torch

from sglang.kernels.ops.activation.silu_mul_mxfp8_cuda import (
    can_use_silu_mul_mxfp8_cuda,
    silu_mul_mxfp8_cuda,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _has_sm100_flashinfer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return False
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
    except ImportError:
        return False
    return True


class TestSiluMulMxfp8Cuda(CustomTestCase):
    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_parity_and_padding_vs_unfused_flashinfer(self):
        # Lazy: fp8_utils defines flashinfer_mxfp8_quantize only on Blackwell with FlashInfer.
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        act = SiluAndMul().cuda()
        torch.manual_seed(42)
        for rows, k in [
            (1, 256),
            (4, 256),
            (7, 192),
            (16, 2048),
            (129, 2048),
            (4096, 2048),
        ]:
            with self.subTest(rows=rows, k=k):
                x = (
                    torch.randn((rows, 2 * k), device="cuda", dtype=torch.bfloat16)
                    * 1.5
                )
                self.assertTrue(can_use_silu_mul_mxfp8_cuda(x))
                q_got, s_got = silu_mul_mxfp8_cuda(x)
                y_ref = act(x)
                q_ref, s_ref = flashinfer_mxfp8_quantize(y_ref, True)
                s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)
                self.assertEqual(q_got.shape, q_ref.shape)
                self.assertEqual(s_got.shape, s_ref_u8.shape)
                self.assertTrue(
                    torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8)),
                    f"FP8 payload mismatch for ({rows}, {k})",
                )
                self.assertTrue(
                    torch.equal(s_got, s_ref_u8),
                    f"UE8M0 swizzled scale mismatch for ({rows}, {k})",
                )


if __name__ == "__main__":
    unittest.main()
