"""CPU guard tests for the fast paged DSA dequant entry and its dispatcher.

Covers the owner-approved review fixes on the migration PR:
- dispatcher routes non-contiguous (gapped) paged buffers to the legacy
  kernel even with SGLANG_DSA_DEQUANT_PAGED_FAST enabled (no regression
  when the opt-in switch is on);
- the fast entry rejects wrong dtype, non-128 group sizes, and out
  tensors living on a different device than the cache.

No GPU work is launched: every assertion trips before the Triton kernel
call, and the routing test patches both kernel entries.
"""

import contextlib
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa import dequant_k_cache as dkc
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


def _contiguous_cache():
    return torch.zeros((2, 3, 512), dtype=FP8)


def _gapped_cache():
    # Same rows carved out of a wider buffer: page rows are not adjacent.
    wide = torch.zeros((2, 3, 576), dtype=FP8)
    return wide[:, :, :512]


class TestDispatcherLayoutRouting(CustomTestCase):
    def _dispatch(self, cache):
        calls = []

        def fake_fast(quant_k_cache, page_table_1_flattened, group_size):
            calls.append("fast")
            return "fast-result"

        def fake_legacy(quant_k_cache, page_table_1_flattened, group_size):
            calls.append("legacy")
            return "legacy-result"

        page_table = torch.arange(cache.shape[0] * cache.shape[1])
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(
                patch.object(
                    envs.SGLANG_DSA_DEQUANT_PAGED_FAST, "get", return_value=True
                )
            )
            stack.enter_context(
                patch.object(dkc, "dequantize_k_cache_paged_fast_dsa", fake_fast)
            )
            stack.enter_context(
                patch.object(dkc, "dequantize_k_cache_paged_dsa", fake_legacy)
            )
            out = dkc.dequantize_k_cache_paged_dsa_dispatch(cache, page_table)
        finally:
            stack.close()
        return calls, out

    def test_contiguous_packed_cache_uses_fast(self):
        calls, out = self._dispatch(_contiguous_cache())
        self.assertEqual(calls, ["fast"])
        self.assertEqual(out, "fast-result")

    def test_gapped_paged_cache_falls_back_to_legacy(self):
        cache = _gapped_cache()
        self.assertFalse(cache.is_contiguous())
        calls, out = self._dispatch(cache)
        self.assertEqual(calls, ["legacy"])
        self.assertEqual(out, "legacy-result")


class TestFastEntryGuards(CustomTestCase):
    def test_uint8_cache_rejected_before_any_load(self):
        cache = torch.zeros((2, 3, 512), dtype=torch.uint8)
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(cache, torch.arange(6))

    def test_non_128_group_size_rejected(self):
        cache = _contiguous_cache()
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(
                cache, torch.arange(6), group_size=256
            )

    def test_out_on_foreign_device_rejected(self):
        cache = torch.zeros((2, 3, 512), dtype=FP8, device="meta")
        page_table = torch.zeros((6,), dtype=torch.int64, device="meta")
        out = torch.zeros((6, 512), dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(cache, page_table, out=out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
