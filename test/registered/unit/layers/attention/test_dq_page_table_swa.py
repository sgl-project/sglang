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
from types import MethodType, SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDqPageTable(CustomTestCase):
    def test_skips_page_aligned_gaps_and_dummy_prefix(self):
        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        table, starts = _dq_page_table([10, 5], page_size=4, device="cpu")
        self.assertEqual(starts, [4, 16])
        self.assertEqual(table.tolist(), list(range(4, 14)) + list(range(16, 21)))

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

    def test_workspace_starts_page_align_each_request(self):
        from sglang.srt.layers.attention.flashinfer_backend import (
            _dq_workspace_starts,
        )

        # page-aligned: ceil(len / page_size) * page_size per request
        self.assertEqual(
            _dq_workspace_starts([1, 4, 5, 8], page_size=4), [4, 8, 12, 20]
        )

    # ---- SWA (window) wrapper page table -------------------------------

    def _extend_forward_batch(self, *, prefix_lens, seq_lens):
        """A minimal ForwardBatch stand-in for the dequant workspace prep."""
        return SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            req_pool_indices=torch.arange(len(seq_lens), dtype=torch.int64),
            extend_prefix_lens_cpu=list(prefix_lens),
            seq_lens_cpu=list(seq_lens),
        )

    def _backend(self, *, sliding_window_size, has_swa_pool, page_size=4):
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )

        backend = SimpleNamespace(
            prefill_uses_dequant_workspace=True,
            page_size=page_size,
            sliding_window_size=sliding_window_size,
            _swa_kv_pool=object() if has_swa_pool else None,
            dq_page_table=None,
            dq_page_table_swa=None,
            dq_paged_kernel_lens=None,
            cpu_req_pool_indices=None,
        )
        backend._prepare_dequant_workspace_metadata_for_extend = MethodType(
            FlashInferAttnBackend._prepare_dequant_workspace_metadata_for_extend,
            backend,
        )
        return backend

    def test_swa_table_ragged_uses_window_clamped_prefix(self):
        # SWA pool present, ragged: the window wrapper sees min(prefix, window).
        backend = self._backend(sliding_window_size=5, has_swa_pool=True)
        batch = self._extend_forward_batch(prefix_lens=[3, 7, 0], seq_lens=[3, 7, 0])
        backend._prepare_dequant_workspace_metadata_for_extend(batch, use_ragged=True)

        # window-clamped lens [3, 5, 0] + the 256 scratch entry
        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        expected, _ = _dq_page_table([3, 5, 0, 256], 4, "cpu")
        self.assertEqual(backend.dq_page_table_swa.tolist(), expected.tolist())
        # and the full wrapper table is the unclamped prefix lengths
        full, _ = _dq_page_table([3, 7, 0, 256], 4, "cpu")
        self.assertEqual(backend.dq_page_table.tolist(), full.tolist())

    def test_swa_table_non_ragged_adds_the_current_chunk(self):
        # SWA pool present, non-ragged: window_read = min(prefix, window) + chunk.
        backend = self._backend(sliding_window_size=5, has_swa_pool=True)
        batch = self._extend_forward_batch(prefix_lens=[7, 1], seq_lens=[10, 3])
        backend._prepare_dequant_workspace_metadata_for_extend(batch, use_ragged=False)

        from sglang.srt.layers.attention.flashinfer_backend import _dq_page_table

        # [min(7,5)+(10-7), min(1,5)+(3-1)] = [8, 3]
        expected, _ = _dq_page_table([8, 3, 256], 4, "cpu")
        self.assertEqual(backend.dq_page_table_swa.tolist(), expected.tolist())
        full, _ = _dq_page_table([10, 3, 256], 4, "cpu")
        self.assertEqual(backend.dq_page_table.tolist(), full.tolist())

    def test_swa_table_without_swa_pool_reads_full_pool_tail(self):
        # No window sub-pool: the window wrapper reads each request's tail of
        # its full-pool dequant region (start + seq - window_read .. start + seq).
        backend = self._backend(sliding_window_size=5, has_swa_pool=False)
        batch = self._extend_forward_batch(prefix_lens=[3, 7, 0], seq_lens=[3, 7, 0])
        backend._prepare_dequant_workspace_metadata_for_extend(batch, use_ragged=True)

        # starts for [3, 7, 0, 256]: [4, 8, 16, 16]
        # request 0 (lens 3): [4, 7); request 1 (lens 5): [8+2, 8+7) = [10, 15);
        # request 2 (lens 0) contributes nothing.
        self.assertEqual(
            backend.dq_page_table_swa.tolist(),
            list(range(4, 7)) + list(range(10, 15)),
        )

    def test_swa_table_stays_none_without_a_window(self):
        backend = self._backend(sliding_window_size=None, has_swa_pool=True)
        batch = self._extend_forward_batch(prefix_lens=[3, 7], seq_lens=[3, 7])
        backend._prepare_dequant_workspace_metadata_for_extend(batch, use_ragged=True)
        self.assertIsNone(backend.dq_page_table_swa)
        # the full table is still built
        self.assertIsNotNone(backend.dq_page_table)


if __name__ == "__main__":
    unittest.main()
