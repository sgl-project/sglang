# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""NVFP4 dequant-workspace page tables for the FlashInfer prefill wrappers.

`_dq_page_table` lays out one page-aligned region per request in the shared
FP8 dequant workspace (a `page_size` dummy prefix first). It maps only the
real token positions, so the padding gaps are skipped and the kernel's
`kv_indptr` lengths must be the real lengths, not the page-aligned ones.

The sliding-window wrapper builds a second table with the same helper: the
window read (``window_read``) covers the prefix's *last* ``min(prefix,
window)`` tokens, plus the current chunk in the non-ragged mode.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDqPageTable(CustomTestCase):
    def test_skips_page_aligned_gaps_and_dummy_prefix(self):
        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        table, starts = _dq_page_table([10, 5], page_size=4, device="cpu")
        self.assertEqual(starts, [4, 16])
        self.assertEqual(
            table.tolist(), list(range(4, 14)) + list(range(16, 21))
        )

    def test_pads_each_request_to_a_page_multiple(self):
        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        # 3 tokens -> one 4-token page; the next request starts a page later.
        _, starts = _dq_page_table([3, 1], page_size=4, device="cpu")
        self.assertEqual(starts, [4, 8])

    def test_empty_request_keeps_its_slot_but_adds_no_entries(self):
        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        table, starts = _dq_page_table([0, 2], page_size=4, device="cpu")
        self.assertEqual(starts, [4, 4])
        self.assertEqual(table.tolist(), [4, 5])


if __name__ == "__main__":
    unittest.main()
