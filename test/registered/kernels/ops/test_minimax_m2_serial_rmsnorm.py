import unittest

import torch

from sglang.srt.models.minimax_m2 import rms_apply_serial, rms_sumsq_serial
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

EPS = 1e-5


def _reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (x_f32 * inv_rms * w.float()).to(x.dtype)


def _serial_rmsnorm(x1, x2, w1, w2):
    sum_sq = rms_sumsq_serial(x1, x2)
    return rms_apply_serial(x1, x2, w1, w2, sum_sq, tp_world=1, eps=EPS)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestMiniMaxM2SerialRMSNorm(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_strided_inputs_write_contiguous_outputs(self):
        # Row slices of one wider buffer, so the input row stride is larger than D.
        B, D1, D2 = 37, 192, 64
        torch.manual_seed(0)
        qk = torch.randn(B, D1 + D2 + 32, dtype=torch.bfloat16, device=self.device)
        x1, x2 = qk[:, :D1], qk[:, D1 : D1 + D2]
        self.assertGreater(x1.stride(0), D1)
        w1 = torch.randn(D1, dtype=torch.bfloat16, device=self.device)
        w2 = torch.randn(D2, dtype=torch.bfloat16, device=self.device)

        out1, out2 = _serial_rmsnorm(x1, x2, w1, w2)

        torch.testing.assert_close(out1, _reference(x1, w1), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out2, _reference(x2, w2), atol=2e-2, rtol=2e-2)

    def test_row_offsets_past_int32(self):
        # (B - 1) * D1 >= 2**31, so int32 row offsets wrap on the last rows.
        D1, D2 = 4096, 128
        B = 2**31 // D1 + 2
        element = torch.tensor([], dtype=torch.bfloat16).element_size()
        needed = 2 * B * (D1 + D2) * element
        free, _ = torch.cuda.mem_get_info()
        if free < needed + (1 << 30):
            self.skipTest(f"needs about {needed / 2**30:.1f} GiB of free GPU memory")

        x1 = torch.ones(B, D1, dtype=torch.bfloat16, device=self.device)
        x2 = torch.ones(B, D2, dtype=torch.bfloat16, device=self.device)
        x1[-1].fill_(2.0)
        x2[-1].fill_(2.0)
        w1 = torch.full((D1,), 0.5, dtype=torch.bfloat16, device=self.device)
        w2 = torch.full((D2,), 0.25, dtype=torch.bfloat16, device=self.device)

        sum_sq = rms_sumsq_serial(x1, x2)
        torch.cuda.synchronize()
        self.assertEqual(sum_sq[B - 1].item(), 4.0 * D1)
        self.assertEqual(sum_sq[2 * B - 1].item(), 4.0 * D2)

        out1, out2 = rms_apply_serial(x1, x2, w1, w2, sum_sq, tp_world=1, eps=EPS)
        torch.cuda.synchronize()
        # Every row normalizes to ones, so each output equals its weight.
        for row in (0, B - 2, B - 1):
            torch.testing.assert_close(out1[row], w1, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(out2[row], w2, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
