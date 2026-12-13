import unittest

import torch
from sglang.kernels.ops.quantization.awq_triton import (
    awq_dequantize_decomposition,
    awq_dequantize_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestAWQTritonEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_block_size_y_larger_than_group_size(self):
        torch.manual_seed(0)
        k_dim, m_dim, group_size = 128, 256, 32
        qweight = torch.randint(
            0, 2**31 - 1, (k_dim, m_dim // 8), dtype=torch.int32, device=self.device
        )
        scales = (
            torch.rand(
                (k_dim // group_size, m_dim), dtype=torch.float16, device=self.device
            )
            + 0.5
        )
        zeros = torch.randint(
            0,
            2**31 - 1,
            (k_dim // group_size, m_dim // 8),
            dtype=torch.int32,
            device=self.device,
        )
        ref = awq_dequantize_decomposition(qweight, scales, zeros)
        for block_size_y in (32, 64, 128):
            got = awq_dequantize_triton(
                qweight, scales, zeros, block_size_x=32, block_size_y=block_size_y
            )
            torch.testing.assert_close(got, ref)

    def test_strided_and_expanded_input_views(self):
        torch.manual_seed(1)
        k_dim, m_full, group_size = 128, 512, 32
        qw_full = torch.randint(
            0, 2**31 - 1, (k_dim, m_full // 8), dtype=torch.int32, device=self.device
        )
        s_full = (
            torch.rand(
                (k_dim // group_size, m_full), dtype=torch.float16, device=self.device
            )
            + 0.25
        )
        z_full = torch.randint(
            0,
            2**31 - 1,
            (k_dim // group_size, m_full // 8),
            dtype=torch.int32,
            device=self.device,
        )
        qw = qw_full[:, 16:48]
        s = s_full[:, 128:384]
        z = z_full[:, 16:48]
        ref = awq_dequantize_decomposition(
            qw.contiguous(), s.contiguous(), z.contiguous()
        )
        got = awq_dequantize_triton(qw, s, z)
        torch.testing.assert_close(got, ref)

        # Broadcast/expanded 1-row scales and zeros (stride(0) == 0).
        s_exp = s_full[:1, 128:384].expand(k_dim // group_size, 256)
        z_exp = z_full[:1, 16:48].expand(k_dim // group_size, 32)
        ref_exp = awq_dequantize_decomposition(
            qw.contiguous(), s_exp.contiguous(), z_exp.contiguous()
        )
        got_exp = awq_dequantize_triton(qw, s_exp, z_exp, block_size_y=64)
        torch.testing.assert_close(got_exp, ref_exp)

    def test_grid_dim_y_above_65535(self):
        k_dim, m_dim, group_size = 65536 * 32, 8, 128
        qweight = torch.zeros(
            (k_dim, m_dim // 8), dtype=torch.int32, device=self.device
        )
        qweight[-1, 0] = 0x12345678
        scales = torch.ones(
            (k_dim // group_size, m_dim), dtype=torch.float16, device=self.device
        )
        zeros = torch.zeros(
            (k_dim // group_size, m_dim // 8), dtype=torch.int32, device=self.device
        )
        out = awq_dequantize_triton(qweight, scales, zeros)
        ref_tail = awq_dequantize_decomposition(qweight[-128:], scales[-1:], zeros[-1:])
        torch.testing.assert_close(out[-128:], ref_tail)

    def test_int64_offsets_above_2pow31_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes < 10 * (1024**3):
            self.skipTest("Requires >= 10 GiB free GPU memory for >2^31 element tensor")
        k_dim, m_dim, group_size = 65664, 32768, 128
        qweight = torch.zeros(
            (k_dim, m_dim // 8), dtype=torch.int32, device=self.device
        )
        qweight[-1, -1] = 0x76543210
        scales = torch.ones(
            (k_dim // group_size, m_dim), dtype=torch.float16, device=self.device
        )
        zeros = torch.zeros(
            (k_dim // group_size, m_dim // 8), dtype=torch.int32, device=self.device
        )
        out = awq_dequantize_triton(qweight, scales, zeros)
        ref_tail = awq_dequantize_decomposition(qweight[-128:], scales[-1:], zeros[-1:])
        torch.testing.assert_close(out[-128:], ref_tail)

    def test_shape_and_block_size_validation(self):
        qweight = torch.zeros((128, 8), dtype=torch.int32, device=self.device)
        scales_bad_cols = torch.ones((4, 32), dtype=torch.float16, device=self.device)
        zeros_bad_cols = torch.zeros((4, 4), dtype=torch.int32, device=self.device)
        with self.assertRaises(AssertionError):
            awq_dequantize_triton(qweight, scales_bad_cols, zeros_bad_cols)

        scales_ok = torch.ones((4, 64), dtype=torch.float16, device=self.device)
        zeros_ok = torch.zeros((4, 8), dtype=torch.int32, device=self.device)
        with self.assertRaises(AssertionError):
            awq_dequantize_triton(qweight, scales_ok, zeros_ok, block_size_y=48)


if __name__ == "__main__":
    unittest.main()
