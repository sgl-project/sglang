import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import flash_attention_v3
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_BLOCKS = 8
PAGE_SIZE = 16
MAX_PAGES = 8


class TestFlashAttentionKVCacheValidation(CustomTestCase):
    def setUp(self):
        self.kernel_calls = []

        def kernel(*args, **kwargs):
            self.kernel_calls.append((args, kwargs))
            return "kernel-output"

        self.kernel = kernel
        for patcher in (
            patch.object(flash_attention_v3, "_is_fa3_supported", lambda: True),
            patch.object(
                flash_attention_v3,
                "_load_fa3_kernels",
                lambda: {
                    "flash_attn_with_kvcache": kernel,
                    "flash_attn_varlen_func": None,
                },
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _call(
        self,
        *,
        page_table,
        cache_seqlens,
        with_k_cache=True,
        k_cache_shape=(NUM_BLOCKS, PAGE_SIZE, 2, 8),
        via_dispatcher=False,
    ):
        q = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
        v_cache = torch.randn(NUM_BLOCKS, PAGE_SIZE, 2, 8, dtype=torch.bfloat16)
        k_cache = (
            torch.randn(*k_cache_shape, dtype=torch.bfloat16)
            if with_k_cache
            else None
        )
        kwargs = dict(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            max_seqlen_q=4,
            causal=True,
        )
        if via_dispatcher:
            return flash_attn_with_kvcache(**kwargs, ver=3)
        return flash_attention_v3.flash_attn_with_kvcache(**kwargs)

    def test_valid_paged_inputs_reach_kernel(self):
        page_table = torch.arange(MAX_PAGES, dtype=torch.int32).view(1, -1)
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        out = self._call(page_table=page_table, cache_seqlens=cache_seqlens)

        self.assertEqual(out, "kernel-output")
        self.assertEqual(len(self.kernel_calls), 1)

    def test_dispatcher_rejects_out_of_range_page_ids(self):
        page_table = torch.full((1, MAX_PAGES), NUM_BLOCKS + 500, dtype=torch.int32)
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        with self.assertRaisesRegex(RuntimeError, r"page_table entries must be in"):
            self._call(
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                via_dispatcher=True,
            )
        self.assertEqual(self.kernel_calls, [])

    def test_rejects_out_of_range_page_ids(self):
        page_table = torch.full((1, MAX_PAGES), NUM_BLOCKS + 500, dtype=torch.int32)
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        with self.assertRaisesRegex(RuntimeError, r"page_table entries must be in"):
            self._call(page_table=page_table, cache_seqlens=cache_seqlens)
        self.assertEqual(self.kernel_calls, [])

    def test_rejects_negative_page_ids(self):
        page_table = torch.arange(MAX_PAGES, dtype=torch.int32).view(1, -1)
        page_table[0, 0] = -1
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        with self.assertRaisesRegex(RuntimeError, r"page_table entries must be in"):
            self._call(page_table=page_table, cache_seqlens=cache_seqlens)
        self.assertEqual(self.kernel_calls, [])

    def test_allows_negative_sentinels_in_unused_columns(self):
        page_table = torch.arange(MAX_PAGES, dtype=torch.int32).view(1, -1)
        page_table[0, 4:] = -1
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        out = self._call(page_table=page_table, cache_seqlens=cache_seqlens)

        self.assertEqual(out, "kernel-output")
        self.assertEqual(len(self.kernel_calls), 1)

    def test_rejects_page_table_too_narrow_for_cache_seqlens(self):
        page_table = torch.arange(2, dtype=torch.int32).view(1, -1)
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        with self.assertRaisesRegex(RuntimeError, r"page_table capacity"):
            self._call(page_table=page_table, cache_seqlens=cache_seqlens)
        self.assertEqual(self.kernel_calls, [])

    def test_rejects_cache_seqlens_beyond_table_width(self):
        page_table = torch.arange(MAX_PAGES, dtype=torch.int32).view(1, -1)
        cache_seqlens = torch.tensor([MAX_PAGES * PAGE_SIZE + 64], dtype=torch.int32)

        with self.assertRaisesRegex(RuntimeError, r"page_table capacity"):
            self._call(page_table=page_table, cache_seqlens=cache_seqlens)
        self.assertEqual(self.kernel_calls, [])

    def test_rejects_int_cache_seqlens_beyond_table_width(self):
        page_table = torch.arange(2, dtype=torch.int32).view(1, -1)

        with self.assertRaisesRegex(ValueError, r"page_table capacity"):
            self._call(page_table=page_table, cache_seqlens=64)
        self.assertEqual(self.kernel_calls, [])

    def test_only_qv_uses_v_cache_bounds(self):
        page_table = torch.arange(MAX_PAGES, dtype=torch.int32).view(1, -1)
        cache_seqlens = torch.tensor([64], dtype=torch.int32)

        out = self._call(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            with_k_cache=False,
        )
        self.assertEqual(out, "kernel-output")

        bad_table = torch.full((1, MAX_PAGES), NUM_BLOCKS, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, r"page_table entries must be in"):
            self._call(
                page_table=bad_table,
                cache_seqlens=cache_seqlens,
                with_k_cache=False,
            )

    def test_non_paged_inputs_are_not_rejected(self):
        cache_seqlens = torch.tensor([64], dtype=torch.int32)
        out = self._call(
            page_table=None,
            cache_seqlens=cache_seqlens,
            k_cache_shape=(1, 64, 2, 8),
        )
        self.assertEqual(out, "kernel-output")


if __name__ == "__main__":
    unittest.main()
