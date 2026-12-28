"""Nemotron Shortcut logit-space routing, SDSA index-key sidecar invariants, and
NVFP4 KV conversion planning."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import sdsa_backend  # noqa: E402
from sglang.srt.mem_cache.sdsa_kv_pool import index_key_pool_info  # noqa: E402
from sglang.srt.models.nemotron_shortcut import route_logit_space  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLogitSpaceRouting(CustomTestCase):
    def test_selects_on_biased_logits_and_weights_unbiased_scores(self):
        # topk(logits + bias) picks experts {0, 2}; topk(sigmoid(logits) + bias)
        # would pick {0, 1}, so this case tells the two bias spaces apart.
        logits = torch.tensor([[4.0, 0.0, 3.5]])
        bias = torch.tensor([0.0, 0.6, 0.0])
        weights, ids = route_logit_space(
            hidden_states=torch.zeros(1, 8),
            gating_output=logits,
            topk=2,
            renormalize=True,
            bias=bias,
        )
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])
        expected = logits[0, ids[0].long()].sigmoid()
        torch.testing.assert_close(weights[0], expected / expected.sum())


class TestSdsaIndexKeySidecar(CustomTestCase):
    def test_index_keys_are_an_indexer_sidecar_of_the_kv_pool(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        index_k_buffer_pool = list(torch.zeros(3, 128, 16).unbind(0))
        info = index_key_pool_info(64, (0, 3, 7), index_k_buffer_pool)
        self.assertIs(info.pool_name, PoolName.INDEXER)
        self.assertIs(info.indices_from_pool, PoolName.KV)
        self.assertEqual(info.layer_ids, (0, 3, 7))
        # A dense MTP draft has no index keys of its own.
        self.assertTrue(info.draft_may_omit)
        buffer_info = info.buffer_info
        self.assertIsInstance(buffer_info, IndexKeyBufferInfo)
        self.assertIs(buffer_info.key_layout, IndexKeyLayout.KEY_ROWS)
        self.assertEqual(buffer_info.compress_ratio, 1)
        # One key per KV slot, viewed as [slots, 1, dim] rows without a copy.
        for buffer, source in zip(buffer_info.buffers, index_k_buffer_pool):
            self.assertEqual(tuple(buffer.shape), (128, 1, 16))
            self.assertEqual(buffer.data_ptr(), source.data_ptr())


class TestNvfp4UnionGroups(CustomTestCase):
    def test_union_groups_cover_rows_and_fit_the_workspace(self):
        # A fresh prefill, a request with more keys than the workspace holds,
        # and a single row; chunks of 5 rows clip the first two.
        top_k, capacity, max_rows, chunk_rows = 4, 16, 3, 5
        spans = [(0, 7, 1), (7, 4, 30), (11, 1, 5)]
        chunks = sdsa_backend._plan_union_groups(
            spans=spans,
            chunk_rows=chunk_rows,
            max_rows=max_rows,
            top_k=top_k,
            capacity=capacity,
        )
        self.assertEqual(len(chunks), 3)
        covered = []
        for c, launches in enumerate(chunks):
            for groups in launches:
                self.assertLessEqual(sum(g[1] for g in groups), max_rows)
                self.assertLessEqual(
                    sum(min(n * top_k, keys) for _, n, _, keys in groups), capacity
                )
                for start, n, request, keys in groups:
                    first, rows, first_keys = spans[request]
                    last = c * chunk_rows + start + n - 1
                    # One request's rows; keys are its last row's causal keys.
                    self.assertTrue(first <= last - n + 1 and last < first + rows)
                    self.assertEqual(keys, first_keys + last - first)
                    covered += range(last - n + 1, last + 1)
        # Every row once, in order, so a launch's groups are contiguous rows.
        self.assertEqual(covered, list(range(12)))


if __name__ == "__main__":
    unittest.main()
