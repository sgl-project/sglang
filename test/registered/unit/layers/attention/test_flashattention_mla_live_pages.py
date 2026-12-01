import unittest

import torch

from sglang.srt.layers.attention.flashattention_backend import _unique_live_pages
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.mla_attention import (
    MLAAttentionCase,
    build_mla_attention_fixture,
    expected_mla_fixture_output,
    run_mla_fixture_eager,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")

# Relative rounding error of fp8 e4m3, which keeps 3 mantissa bits.
_FP8_E4M3_TOL = 2**-4


class TestUniqueLivePages(CustomTestCase):
    def test_shared_pages_are_read_once_and_stale_entries_never(self):
        """Rows that share a prefix must not multiply the pages read.

        Entries past a row's last page can hold stale or out-of-range ids, so
        reading them would fault or copy pages the batch does not use.
        """
        page_size = 64
        stale = 2**30
        page_table = torch.tensor(
            [[7, 3, 9, stale, stale], [7, 3, 5, 2, 8]],
            dtype=torch.int32,
            device="cuda",
        )
        cache_seqlens = torch.tensor(
            [2 * page_size + 1, 5 * page_size], dtype=torch.int32, device="cuda"
        )

        pages, compact_page_table = _unique_live_pages(
            page_table, cache_seqlens, page_size
        )

        self.assertEqual(pages.tolist(), [2, 3, 5, 7, 8, 9])
        self.assertEqual(compact_page_table.dtype, page_table.dtype)
        self.assertEqual(
            pages[compact_page_table.long()].tolist(),
            [[7, 3, 9, 2, 2], [7, 3, 5, 2, 8]],
        )


class TestFlashAttentionMlaExtendMemory(CustomTestCase):
    def test_fa3_fp8_extend_does_not_convert_whole_pool(self):
        """Absorbed-MLA extend with a cached prefix used to cast every pool slot.

        That transient copy OOMed servers whose free memory after KV-pool
        allocation was smaller than the pool in the query dtype.
        """
        case = MLAAttentionCase(
            name="fa3_fp8_extend_cached_prefix",
            backend="fa3",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            page_size=64,
            prefix_lens=(130, 1000),
            extend_lens=(37, 64),
        )
        fixture = build_mla_attention_fixture(
            self,
            case,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            hidden_size=1024,
            max_context_len=32768,
            fp8_kv_cache=True,
        )
        key_buffer = fixture.runner.token_to_kv_pool.get_key_buffer(0)
        full_cast_bytes = key_buffer.numel() * torch.bfloat16.itemsize

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
        actual = run_mla_fixture_eager(fixture)
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - allocated_before

        self.assertLess(peak_bytes, full_cast_bytes)
        torch.testing.assert_close(
            actual,
            expected_mla_fixture_output(fixture),
            atol=_FP8_E4M3_TOL,
            rtol=_FP8_E4M3_TOL,
        )


if __name__ == "__main__":
    unittest.main()
