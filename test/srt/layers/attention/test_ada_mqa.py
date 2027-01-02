import unittest

import torch

from sglang.srt.layers.attention.qsa.ada_mqa import decode as ada_decode
from sglang.srt.layers.attention.qsa.ada_mqa import prefill as ada_prefill
from sglang.srt.layers.attention.qsa.ada_mqa import (
    prefill_relative as ada_prefill_relative,
)
from sglang.srt.layers.attention.qsa.mqa import (
    torch_qsa_mqa_decode,
    torch_qsa_mqa_prefill,
    torch_qsa_mqa_prefill_relative,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Ada QSA MQA tests")
class TestAdaQSAMQA(unittest.TestCase):
    def test_prefill_matches_torch_with_noncontiguous_cpu_bounds(self):
        torch.manual_seed(0)
        q = torch.randn(16, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(64, 1, 128, device="cuda", dtype=torch.bfloat16)
        # Non-contiguous CPU int64 bounds to verify normalization onto q.device
        row_starts = torch.zeros(32, dtype=torch.int64)[::2]
        row_ends = torch.arange(1, 33, dtype=torch.int64)[::2]

        out_ada = ada_prefill(q, k, row_starts, row_ends)
        out_ref = torch_qsa_mqa_prefill(q, k, row_starts.to("cuda"), row_ends.to("cuda"))
        torch.testing.assert_close(out_ada, out_ref, rtol=1e-3, atol=1e-3)

    def test_prefill_relative_matches_torch_packed_multireq(self):
        torch.manual_seed(2)
        # 13 queries across 2 packed requests (straddles an 8-row tile boundary!)
        q = torch.randn(13, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(96, 1, 128, device="cuda", dtype=torch.bfloat16)
        row_starts = torch.tensor([0] * 5 + [40] * 8, dtype=torch.int64)
        row_ends = torch.tensor(
            [10, 15, 20, 25, 30, 50, 55, 60, 65, 70, 75, 80, 90], dtype=torch.int64
        )
        width = 64

        out_ada = ada_prefill_relative(q, k, row_starts, row_ends, width)
        out_ref = torch_qsa_mqa_prefill_relative(
            q, k, row_starts.to("cuda"), row_ends.to("cuda"), width
        )
        torch.testing.assert_close(out_ada, out_ref, rtol=1e-3, atol=1e-3)

    def test_decode_matches_torch(self):
        torch.manual_seed(1)
        bs, heads, dim = 2, 4, 128
        num_pages, page_size = 8, 16
        max_model_len = num_pages * page_size

        q = torch.randn(bs, heads, dim, device="cuda", dtype=torch.bfloat16)
        k_cache = torch.randn(num_pages, page_size, 1, dim, device="cuda", dtype=torch.bfloat16)
        page_table = torch.tensor(
            [[0, 2, 4, 6, 1, 3, 5, 7], [7, 5, 3, 1, 6, 4, 2, 0]],
            device="cuda",
            dtype=torch.int32,
        )
        context_lens = torch.tensor([37, 92], device="cuda", dtype=torch.int32)

        out_ada = ada_decode(q, k_cache, page_table, context_lens, max_model_len)
        out_ref = torch_qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len)
        torch.testing.assert_close(out_ada, out_ref, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
