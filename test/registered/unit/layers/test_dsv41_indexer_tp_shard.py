"""TP row sharding for the V4.1 prefill and verify indexers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_row_alignment,
    flat_index_logits_rows_per_tile,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import DeepGEMMPrefillData
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class IndexerInputSink:
    """Stop at the GPU backend boundary, retaining the actual dispatch inputs."""

    def topk_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill_graph(self, inputs, padded_rows, table):
        self.inputs = inputs


class TestPrefillQueryView(CustomTestCase):
    def test_narrow_preserves_global_k_and_slices_all_row_operands(self):
        data = DeepGEMMPrefillData(
            k_slots=torch.arange(30),
            request_starts=torch.tensor([0] * 5 + [10] * 3),
            lens_per_request=[10, 0, 20],
            rows_per_request=[5, 0, 3],
            compress_lens=torch.arange(8),
            q_fp4=torch.arange(8 * 2 * 64).view(8, 2, 64),
            q_sf=torch.arange(16).view(8, 2),
            weights=torch.arange(16).view(8, 2).float(),
        )
        for rows, counts in ((slice(3, 7), [2, 0, 2]), (slice(8, 8), [0, 0, 0])):
            with self.subTest(rows=rows):
                local = data.narrow(rows)
                self.assertEqual(local.rows_per_request, counts)
                self.assertEqual(local.num_rows, sum(counts))
                self.assertIs(local.k_slots, data.k_slots)
                self.assertIs(local.lens_per_request, data.lens_per_request)
                for field in (
                    "request_starts",
                    "compress_lens",
                    "q_fp4",
                    "q_sf",
                    "weights",
                ):
                    original = getattr(data, field)
                    view = getattr(local, field)
                    torch.testing.assert_close(view, original[rows])
                    self.assertEqual(
                        view.untyped_storage().data_ptr(),
                        original.untyped_storage().data_ptr(),
                    )
        self.assertEqual(data.rows_per_request, [5, 0, 3])

    @patch("torch.version.cuda", None)
    def test_shard_and_budget_tiles_share_mma_alignment(self):
        # Test the host-side alignment math, not GPU-specific wave rounding.
        # A CUDA-built torch can be present in CPU CI; probing its SM count
        # would initialize CUDA in the fork worker.
        for heads in (16, 32, 64):
            alignment = flat_index_logits_row_alignment(heads)
            tile = flat_index_logits_rows_per_tile(
                1024, 4096, heads=heads, budget_bytes=4096 * 4 * 13
            )
            self.assertEqual(tile % alignment, 0)
            self.assertLessEqual(tile, 13)


class TestVerifyRowShard(CustomTestCase):
    def shard(self, rows, rank, *, overlap=False, topk=2, tp=8, ratio=1, verify=True):
        selector = TopKSelector(DSATopKBackend.SGL_KERNEL)
        inputs = SimpleNamespace(
            req_rows=torch.empty(rows), compress_ratio=ratio, is_verify=verify
        )
        parallel = SimpleNamespace(
            attn_tp_rank=rank, attn_tp_group=None, attn_tp_size=8, tp_size=tp
        )
        with (
            patch.object(
                dense_blocks,
                "get_platform",
                return_value=SimpleNamespace(is_sm120=True),
            ),
            patch.object(dense_blocks, "get_parallel", return_value=parallel),
            envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_TOPK_V2_MODE.override(topk),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(overlap),
        ):
            return dense_blocks._verify_row_shard(inputs, selector)

    def test_contiguous_rows(self):
        for rows, per_rank in ((72, 9), (102, 13), (120, 15)):
            for rank in range(8):
                with self.subTest(rows=rows, rank=rank):
                    shard = self.shard(rows, rank)
                    self.assertEqual(shard.rows_per_rank(rows), per_rank)
                    self.assertEqual(
                        shard.local_rows(rows),
                        slice(rank * per_rank, min(rows, (rank + 1) * per_rank)),
                    )

    def test_replicated_fallback(self):
        # At 42 rows the last rank would be empty. All ranks must skip the gather.
        for rank in range(8):
            self.assertIsNone(self.shard(42, rank))
        for kwargs in (
            dict(overlap=True),
            dict(topk=1),
            dict(tp=16),
            dict(verify=False),
            dict(ratio=2),
        ):
            with self.subTest(**kwargs):
                self.assertIsNone(self.shard(72, 0, **kwargs))


if __name__ == "__main__":
    unittest.main()
