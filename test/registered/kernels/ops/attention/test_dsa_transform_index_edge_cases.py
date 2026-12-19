import unittest

import torch
from sglang.kernels.ops.attention.dsa.transform_index import (
    prepare_trtllm_nope_sparse_metadata,
    transform_index_page_table_dcp,
    transform_index_page_table_decode,
    transform_index_page_table_prefill,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDSATransformIndexEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_oob_topk_ge_width_returns_minus_one(self):
        pt = torch.arange(2 * 64, dtype=torch.int32, device=self.device).view(2, 64)
        pt = pt + 100
        topk_small = torch.tensor(
            [[0, 63, 64, 70, -1], [1, 2, 64, 99, 63]],
            dtype=torch.int32,
            device=self.device,
        )
        expected = torch.tensor(
            [[100, 163, -1, -1, -1], [165, 166, -1, -1, 227]],
            dtype=torch.int32,
            device=self.device,
        )
        out_dec = transform_index_page_table_decode(pt, topk_small)
        out_pre = transform_index_page_table_prefill(
            pt, topk_small, extend_lens_cpu=[1, 1]
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out_dec, expected, rtol=0, atol=0)
        torch.testing.assert_close(out_pre, expected, rtol=0, atol=0)

        topk_2048 = torch.zeros((2, 2048), dtype=torch.int32, device=self.device)
        topk_2048[0, 5] = 64
        topk_2048[1, 7] = 1000
        out_2048 = transform_index_page_table_decode(pt, topk_2048)
        torch.cuda.synchronize()
        self.assertEqual(out_2048[0, 5].item(), -1)
        self.assertEqual(out_2048[1, 7].item(), -1)
        self.assertEqual(out_2048[0, 0].item(), 100)
        self.assertEqual(out_2048[1, 0].item(), 164)

    def test_decode_2048_strided_views(self):
        pt = torch.arange(4 * 128, dtype=torch.int32, device=self.device).view(4, 128)
        pt = pt + 1000
        backing = (
            torch.arange(4 * 2100, dtype=torch.int32, device=self.device).view(4, 2100)
            % 128
        )
        topk_view = backing[:, :2048]
        res_backing = torch.full((4, 2100), -777, dtype=torch.int32, device=self.device)
        res_view = res_backing[:, :2048]

        out = transform_index_page_table_decode(pt, topk_view, result=res_view)
        torch.cuda.synchronize()
        expected = torch.gather(pt, 1, topk_view.long())
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        self.assertTrue((res_backing[:, 2048:] == -777).all())

    def test_prefill_grid_y_above_65535(self):
        seq_len = 262144  # block_q=4 -> 65536 q tiles > CUDA gridDim.y limit (65535)
        pt = torch.arange(128, dtype=torch.int32, device=self.device).view(1, 128) + 500
        topk = torch.zeros((seq_len, 16), dtype=torch.int32, device=self.device)
        topk[-1, 0] = 127
        topk[-1, 1] = -1
        topk[-1, 2] = 128  # OOB >= width -> -1
        out = transform_index_page_table_prefill(pt, topk, extend_lens_cpu=[seq_len])
        torch.cuda.synchronize()
        self.assertEqual(out[0, 0].item(), 500)
        self.assertEqual(out[-1, 0].item(), 627)
        self.assertEqual(out[-1, 1].item(), -1)
        self.assertEqual(out[-1, 2].item(), -1)

    def test_empty_and_zero_topk_and_dcp_validation(self):
        pt0 = torch.empty((0, 64), dtype=torch.int32, device=self.device)
        tk0 = torch.empty((0, 16), dtype=torch.int32, device=self.device)
        self.assertEqual(transform_index_page_table_decode(pt0, tk0).shape, (0, 16))

        pt_z = torch.zeros((4, 64), dtype=torch.int32, device=self.device)
        tk_z = torch.empty((4, 0), dtype=torch.int32, device=self.device)
        self.assertEqual(transform_index_page_table_decode(pt_z, tk_z).shape, (4, 0))

        pt_m0 = torch.empty((0, 16), dtype=torch.int32, device=self.device)
        self.assertEqual(prepare_trtllm_nope_sparse_metadata(pt_m0).shape, (0,))

        pt_mz = torch.empty((4, 0), dtype=torch.int32, device=self.device)
        lens_z = prepare_trtllm_nope_sparse_metadata(pt_mz)
        torch.cuda.synchronize()
        self.assertTrue((lens_z == 1).all())

        backing = torch.arange(8 * 32, dtype=torch.int32, device=self.device).view(
            8, 32
        )
        res, counts = transform_index_page_table_dcp(
            backing[:, :16], dcp_size=2, dcp_rank=0
        )
        torch.cuda.synchronize()
        self.assertEqual(res.shape, (8, 16))
        self.assertTrue((counts == 8).all())

        with self.assertRaises(ValueError):
            transform_index_page_table_dcp(backing[:, :16], dcp_size=0, dcp_rank=0)
        with self.assertRaises(ValueError):
            transform_index_page_table_dcp(backing[:, :16], dcp_size=2, dcp_rank=2)

    def test_int64_offsets_above_2pow31_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 12 * 1024**3:
            self.skipTest("Requires >= 12 GiB free GPU memory")
        rows, cols = 16385, 131072  # 16384 * 131072 == 2^31
        pt = torch.zeros((rows, cols), dtype=torch.int32, device=self.device)
        pt[16384, 5] = 424242
        topk = torch.full((rows, 16), -1, dtype=torch.int32, device=self.device)
        topk[16384, 0] = 5
        out_dec = transform_index_page_table_decode(pt, topk)
        out_pre = transform_index_page_table_prefill(
            pt, topk, extend_lens_cpu=[1] * rows
        )
        torch.cuda.synchronize()
        self.assertEqual(out_dec[16384, 0].item(), 424242)
        self.assertEqual(out_pre[16384, 0].item(), 424242)


if __name__ == "__main__":
    unittest.main()
