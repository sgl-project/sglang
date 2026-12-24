"""Check BF16 MLU Indexer K cache writes and paged gathers preserve token order.

Shuffled pages and partial final pages must recover exactly the written keys.
No model weights or server are needed.

Run on one MLU:
    python test/registered/kernels/ops/kvcache/test_dsa_index_cache_mlu.py
"""

import unittest

import torch

from sglang.srt.hardware_backend.mlu.memory_pool import MLUDSATokenToKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestMLUDSAIndexKeyCache(CustomTestCase):
    def test_write_and_gather_preserve_token_order(self):
        """Read keys in request order despite shuffled pages and partial last pages."""
        for page_size in (1, 16, 32, 64, 128):
            with self.subTest(page_size=page_size):
                with get_parallel().override(attn_dcp_size=1, dcp_enabled=False):
                    pool = MLUDSATokenToKVPool(
                        size=4 * page_size,
                        page_size=page_size,
                        dtype=torch.bfloat16,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        kv_cache_dim=576,
                        index_head_dim=128,
                        layer_num=1,
                        device="mlu",
                        enable_memory_saver=False,
                    )
                lengths = [page_size + 1, min(page_size + 3, 2 * page_size)]
                pages = torch.tensor([[3, 1], [4, 2]], dtype=torch.int32)
                slots = torch.cat(
                    [
                        (row[:, None] * page_size + torch.arange(page_size)).flatten()[
                            :length
                        ]
                        for row, length in zip(pages, lengths)
                    ]
                ).to(device="mlu", dtype=torch.int32)
                expected = (
                    torch.arange(sum(lengths) * 128).remainder(251).reshape(-1, 128)
                ).to(torch.bfloat16)

                pool.set_index_k_scale_buffer(
                    layer_id=0,
                    loc=slots,
                    index_k=expected.to("mlu"),
                    index_k_scale=None,
                )
                actual, _ = pool.get_index_k_scale_buffer(
                    layer_id=0,
                    seq_len_tensor=torch.tensor(lengths),
                    page_indices=pages.to("mlu"),
                    seq_len_sum=sum(lengths),
                    max_seq_len=max(lengths),
                )
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
