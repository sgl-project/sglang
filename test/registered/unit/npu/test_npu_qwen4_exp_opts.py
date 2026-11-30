import sys
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNPUQwen4ExpOpts(CustomTestCase):
    def test_ple_grouped_norm_falls_back_when_sgl_kernel_npu_missing(self):
        from sglang.srt.models import qwen4_exp

        norm = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            hidden_size=10240, group_size=2560, eps=1e-6
        ).to(torch.bfloat16)
        x = torch.randn((4, 10240), dtype=torch.bfloat16)

        with patch.object(qwen4_exp, "_is_npu", False):
            ref = norm(x)

        with (
            patch.object(qwen4_exp, "_is_npu", True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": None}),
        ):
            act = norm(x)

        torch.testing.assert_close(act, ref, atol=0.0, rtol=0.0)

    def test_qsa_logical_to_physical_1d_matches_2d_indexing(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa

        num_reqs, max_seq = 4, 32
        req_to_token = torch.arange(
            num_reqs * max_seq, dtype=torch.int32
        ).reshape(num_reqs, max_seq)
        metadata = SimpleNamespace(
            token_to_batch_idx=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            sequence_lengths=torch.tensor([25, 12, 8, 32], dtype=torch.int32),
            is_cuda_graph=True,
            req_to_token=req_to_token,
            row_req_pool_indices=torch.tensor([3, 1, 0, 2], dtype=torch.int32),
        )
        logical_indices = torch.tensor(
            [
                [0, 5, 10, -1, 15, 20, -1, 31],
                [1, 2, 3, 4, 5, 6, 7, 8],
                [-1, -1, 0, 1, 2, 3, 4, 5],
                [31, 30, 29, 28, -1, 0, 1, 2],
            ],
            dtype=torch.int32,
        )

        with patch.object(qsa, "_is_npu", False):
            ref = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata
            )
        with patch.object(qsa, "_is_npu", True):
            act = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata
            )

        torch.testing.assert_close(act, ref, atol=0, rtol=0)

    def test_fp8_embedding_uint8_gather_matches_float8_gather(self):
        weight_fp8 = torch.randn((64, 32), dtype=torch.float32).to(torch.float8_e4m3fn)
        idx = torch.tensor([0, 7, 15, 63, 3], dtype=torch.long)

        ref = torch.nn.functional.embedding(idx, weight_fp8)
        act = torch.nn.functional.embedding(idx, weight_fp8.view(torch.uint8)).view(
            weight_fp8.dtype
        )

        self.assertEqual(act.dtype, ref.dtype)
        torch.testing.assert_close(act.view(torch.uint8), ref.view(torch.uint8))


if __name__ == "__main__":
    unittest.main()
