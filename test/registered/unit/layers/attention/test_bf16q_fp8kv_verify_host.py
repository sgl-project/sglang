# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Host-side shape logic of the bqv BF16-Q x FP8-KV global-layer attention kernel."""

import importlib
import importlib.util
import sys
import unittest
from contextlib import contextmanager
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PKG = "sglang.srt.layers.attention.bf16q_fp8kv_verify"
_DSL_MODULES = (
    "cuda",
    "cuda.bindings",
    "cuda.bindings.driver",
    "cutlass",
    "cutlass.cute",
    "cutlass.cute.nvgpu",
    "cutlass.cute.runtime",
    "cutlass._mlir",
    "cutlass._mlir.dialects",
    "cutlass.experimental",
    "cutlass.experimental.cuda",
    "cutlass.cutlass_dsl",
)


@contextmanager
def kernel_module(name: str):
    """Import ``bf16q_fp8kv_verify.<name>``. The host helpers are plain torch; the CuTe DSL
    kernel definitions only need the cutlass / cuda-python names at import, so those are
    stubbed when nvidia-cutlass-dsl is not installed (CPU CI)."""
    if importlib.util.find_spec("cutlass") is not None:
        yield importlib.import_module(f"{_PKG}.{name}")
        return
    stubs = {n: mock.MagicMock(name=n) for n in _DSL_MODULES}
    with mock.patch.dict(sys.modules, stubs):
        for loaded in [m for m in sys.modules if m.startswith(_PKG + ".")]:
            del sys.modules[loaded]
        yield importlib.import_module(f"{_PKG}.{name}")


FP8 = torch.float8_e4m3fn


class TestBqvVerifyHost(CustomTestCase):
    def test_paged_view_layouts(self):
        with kernel_module("verify_attention") as va:
            pages = 3
            # NHD pool rows [slots, kv heads, dim] -> [pages, 64, kv heads, dim]
            nhd = torch.zeros(pages * 64, 2, 128, dtype=FP8)
            self.assertEqual(tuple(va.paged_view(nhd, 2).shape), (pages, 64, 2, 128))
            # HND [pages, kv heads, 64, dim] (the backend's decode view) -> permuted
            hnd = torch.zeros(pages, 2, 64, 128, dtype=FP8)
            view = va.paged_view(hnd, 2)
            self.assertEqual(tuple(view.shape), (pages, 64, 2, 128))
            self.assertEqual(view.data_ptr(), hnd.data_ptr())
            self.assertEqual(view.stride(), (2 * 64 * 128, 128, 64 * 128, 1))
            same = torch.zeros(pages, 64, 1, 128, dtype=FP8)
            self.assertIs(va.paged_view(same, 1), same)
            with self.assertRaises(ValueError):
                va.paged_view(torch.zeros(pages, 32, 1, 128, dtype=FP8), 1)

    def test_unsupported(self):
        with kernel_module("verify_attention") as va:
            kv = va.paged_view(torch.zeros(4, 1, 64, 128, dtype=FP8), 1)
            self.assertIsNone(va.unsupported(kv, kv, 8, 8, 1))
            self.assertIsNone(va.unsupported(kv, kv, va.MAX_QT, 8, va.MAX_REQS))
            self.assertIn("q_tokens", va.unsupported(kv, kv, 0, 8, 1))
            self.assertIn("q_tokens", va.unsupported(kv, kv, va.MAX_QT + 1, 8, 1))
            self.assertIn("q heads", va.unsupported(kv, kv, 8, 16, 1))
            self.assertIn("requests", va.unsupported(kv, kv, 8, 8, va.MAX_REQS + 1))
            bf16 = torch.zeros(4, 64, 1, 128, dtype=torch.bfloat16)
            self.assertIn("kv", va.unsupported(bf16, bf16, 8, 8, 1))
            dim64 = torch.zeros(4, 64, 1, 64, dtype=FP8)
            self.assertIn("layout", va.unsupported(dim64, dim64, 8, 8, 1))
            kv2 = va.paged_view(torch.zeros(4, 2, 64, 128, dtype=FP8), 2)
            self.assertIsNone(va.unsupported(kv2, kv2, 8, 16, va.MAX_REQS))
            kv3 = va.paged_view(torch.zeros(4, 3, 64, 128, dtype=FP8), 3)
            self.assertIn("layout", va.unsupported(kv3, kv3, 8, 24, 1))

    def test_merge_rows_from_16_items(self):
        with kernel_module("verify_attention") as va:
            self.assertFalse(va._merge_rows(1))
            self.assertFalse(va._merge_rows(va.MERGE_ROWS_MIN_ITEMS - 1))
            self.assertTrue(va._merge_rows(va.MERGE_ROWS_MIN_ITEMS))


class TestXkExtendPlan(CustomTestCase):
    """build_plan: every new token's chunk row sees exactly its causal keys."""

    def check(self, prefix_lens, extend_lens):
        with kernel_module("extend_attention") as xa:
            chunk = xa.CHUNK
            reqs = len(prefix_lens)
            page_table = torch.arange(reqs * 40, dtype=torch.int32).view(reqs, 40)
            plan = xa.build_plan(prefix_lens, extend_lens, page_table, "cpu")
            chunks = sum(-(-n // chunk) for n in extend_lens)
            self.assertEqual((plan.chunks, plan.rows), (chunks, chunks * chunk))
            self.assertEqual(plan.identity, all(n % chunk == 0 for n in extend_lens))
            self.assertEqual(tuple(plan.q_src.shape), (plan.rows,))
            self.assertEqual(plan.seq_lens.dtype, torch.int32)
            self.assertEqual(tuple(plan.block_table.shape), (chunks, 40))
            row0 = 0
            for b, (p, n) in enumerate(zip(prefix_lens, extend_lens)):
                for t in range(n):
                    r = row0 + t
                    cr = r if plan.identity else int(plan.keep_src[r])
                    c, j = divmod(cr, chunk)
                    # chunk row j holds token r and sees keys < seq_len - CHUNK + j + 1
                    self.assertEqual(int(plan.q_src[cr]), r)
                    self.assertEqual(int(plan.seq_lens[c]) - chunk + j, p + t)
                    self.assertTrue(torch.equal(plan.block_table[c], page_table[b]))
                row0 += n
            # pad rows of a short request repeat its tokens (their outputs are dropped)
            self.assertTrue(bool((plan.q_src >= 0).all() and (plan.q_src < row0).all()))

    def test_whole_chunks(self):
        self.check([0, 4096], [256, 32])

    def test_ragged_tails_and_short_requests(self):
        self.check([1000, 0, 70, 5], [300, 7, 16, 17])

    def test_requests_without_new_tokens_are_skipped(self):
        self.check([128, 64, 0], [40, 0, 3])


if __name__ == "__main__":
    unittest.main()
