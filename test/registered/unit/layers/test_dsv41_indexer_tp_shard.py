"""Eager-only TP row sharding and query views for the V4.1 prefill indexer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_row_alignment,
    flat_index_logits_rows_per_tile,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
    _DEEP_GEMM_SCORE_BUDGET_BYTES,
    DeepGEMMPrefillData,
    _prefill_score_budget_bytes,
)
from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_row_bytes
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


class TestPrefillScoreBudget(CustomTestCase):
    def test_defaults_and_large_flag(self):
        with envs.SGLANG_OPT_DSV41_PREFILL_SCORE_BUDGET_MB.override(0):
            with envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.override(False):
                self.assertEqual(_prefill_score_budget_bytes(1 << 30), 1 << 30)
            with envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.override(True):
                self.assertEqual(_prefill_score_budget_bytes(1 << 30), 2 << 30)

    def test_budget_mb_overrides_defaults_and_large_flag(self):
        for large in (False, True):
            with self.subTest(large=large):
                with (
                    envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.override(large),
                    envs.SGLANG_OPT_DSV41_PREFILL_SCORE_BUDGET_MB.override(256),
                ):
                    self.assertEqual(_prefill_score_budget_bytes(2 << 30), 256 << 20)
                    self.assertEqual(_prefill_score_budget_bytes(1 << 30), 256 << 20)

    @patch("torch.version.cuda", "12.9")
    @patch(
        "sglang.kernels.ops.attention.dsv4.index_logits.current_arch",
        lambda: SimpleNamespace(num_sms=148),
    )
    def test_budget_mb_shrinks_long_prompt_tiles(self):
        # A ~296K-token cold prompt on a ratio-1 index layer, one 4096-row
        # chunk, 64 index heads on a 148-SM B200 (num_sms mocked, so CUDA is
        # never initialized): the default budget gives 1776-row tiles
        # (~1 GiB of bf16 logits), 256 MiB gives 224-row tiles (~127 MiB).
        rows, width, heads = 4096, 297_000, 64

        def rows_per_tile(budget_mb):
            with (
                envs.SGLANG_OPT_DSV41_PREFILL_SCORE_BUDGET_MB.override(budget_mb),
                envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.override(False),
            ):
                budget = _prefill_score_budget_bytes(_DEEP_GEMM_SCORE_BUDGET_BYTES)
            return budget, flat_index_logits_rows_per_tile(
                rows, width, heads=heads, budget_bytes=budget
            )

        _, default = rows_per_tile(0)
        budget, capped = rows_per_tile(256)
        self.assertEqual((default, capped), (1776, 224))
        self.assertEqual(capped % flat_index_logits_row_alignment(heads), 0)
        self.assertLessEqual(capped * mqa_logits_row_bytes(width), budget)


if __name__ == "__main__":
    unittest.main()
