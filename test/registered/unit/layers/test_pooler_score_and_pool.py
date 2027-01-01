"""Pooler score_and_pool packing and L2-normalized embedding contracts.

All tests run on CPU — no GPU required.  MIS delimiter positions are passed
via forward_batch.multi_item_delimiter_indices (pre-computed by the caller).
Half-precision embeddings must match float32 L2 normalization cast back to
the model dtype, including the ragged list-of-tensors path.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.pooler import (
    Pooler,
    PoolingType,
    score_and_pool,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_forward_batch(
    extend_seq_lens,
    multi_item_delimiter_indices=None,
    token_indices_to_pool=None,
    return_pooled_hidden_states=False,
    is_prefill_only=True,
    dimensions=None,
):
    """Build a minimal ForwardBatch stub for pooler unit tests."""
    return SimpleNamespace(
        extend_seq_lens=torch.tensor(extend_seq_lens, dtype=torch.long),
        extend_seq_lens_cpu=extend_seq_lens,
        multi_item_delimiter_indices=multi_item_delimiter_indices,
        token_indices_to_pool=token_indices_to_pool,
        dimensions=dimensions,
        return_pooled_hidden_states=return_pooled_hidden_states,
        is_prefill_only=is_prefill_only,
    )


def _fp32_normalized_reference(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize in float32, then cast back to the input dtype."""
    return F.normalize(x.float(), p=2, dim=-1).to(x.dtype)


class TestScoreAndPool(CustomTestCase):
    """Unit tests for the score_and_pool helper function."""

    def setUp(self):
        torch.manual_seed(42)
        self.hidden_dim = 8
        self.num_labels = 2
        self.score_head = nn.Linear(self.hidden_dim, self.num_labels, bias=False)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=False)

    def test_mis_extracts_positions_before_delimiter(self):
        """Verify MIS picks hidden states at index (delimiter_position - 1)."""
        # Delimiters at indices 2 and 5 -> extract hidden at indices 1 and 4
        input_ids = torch.tensor([10, 11, 99, 20, 21, 99])
        hidden = (
            torch.arange(len(input_ids))
            .unsqueeze(1)
            .float()
            .expand(-1, self.hidden_dim)
            .clone()
        )
        fb = _make_forward_batch(
            extend_seq_lens=[len(input_ids)],
            multi_item_delimiter_indices=[torch.tensor([2, 5])],
        )

        identity_head = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.eye_(identity_head.weight)

        out = score_and_pool(identity_head, self.pooler, hidden, fb, input_ids)

        scores = out.embeddings[0]
        torch.testing.assert_close(scores[0], hidden[1])
        torch.testing.assert_close(scores[1], hidden[4])

    def test_single_item_scores_match_manual_computation(self):
        """Single-item scores equal score_head applied to pooled hidden states."""
        hidden = torch.randn(8, self.hidden_dim)
        fb = _make_forward_batch(extend_seq_lens=[5, 3])
        input_ids = torch.arange(8)

        out = score_and_pool(self.score_head, self.pooler, hidden, fb, input_ids)

        pooled = self.pooler(hidden, fb).embeddings
        expected = self.score_head(pooled)
        torch.testing.assert_close(out.embeddings, expected)

    def test_mean_pooling_respects_packed_sequence_boundaries(self):
        hidden = torch.tensor([[1.0], [3.0], [7.0], [9.0], [11.0]])
        fb = _make_forward_batch(extend_seq_lens=[2, 3])
        pooler = Pooler(pooling_type=PoolingType.MEAN, normalize=False)

        pooled = pooler(hidden, fb).embeddings

        torch.testing.assert_close(pooled, torch.tensor([[2.0], [9.0]]))

    def test_mean_pooling_short_request_after_long_one_in_half_precision(self):
        """In fp16/bf16, a short request after a long one pools as it would alone."""
        torch.manual_seed(0)
        # Nonzero mean, like real encoder outputs, so the running sum grows large.
        hidden = torch.randn(2048 + 8, 16) + 3.0
        fb = _make_forward_batch(extend_seq_lens=[2048, 8])
        pooler = Pooler(pooling_type=PoolingType.MEAN, normalize=False)

        for dtype in (torch.float16, torch.bfloat16):
            hidden_lp = hidden.to(dtype)
            pooled = pooler(hidden_lp, fb).embeddings
            expected = hidden_lp[2048:].float().mean(dim=0)
            torch.testing.assert_close(pooled[1].float(), expected, atol=0.05, rtol=0)

    def test_setwise_extracts_at_anchor_positions(self):
        """Setwise pools AT the anchor index (no delimiter-1 shift)."""
        input_ids = torch.tensor([0, 1, 2, 3, 4, 5])
        hidden = (
            torch.arange(len(input_ids))
            .unsqueeze(1)
            .float()
            .expand(-1, self.hidden_dim)
            .clone()
        )
        fb = _make_forward_batch(
            extend_seq_lens=[len(input_ids)],
            token_indices_to_pool=[torch.tensor([2, 5])],
        )

        identity_head = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.eye_(identity_head.weight)

        out = score_and_pool(identity_head, self.pooler, hidden, fb, input_ids)

        scores = out.embeddings[0]
        # Pooled exactly at indices 2 and 5 (not 1 and 4).
        torch.testing.assert_close(scores[0], hidden[2])
        torch.testing.assert_close(scores[1], hidden[5])


class TestDisableNormalizeEmbedding(CustomTestCase):
    """Pooler reads the flag from a published config, so these tests publish one."""

    def setUp(self):
        torch.manual_seed(42)
        self.hidden = torch.randn(4, 8)
        self.fb = _make_forward_batch(extend_seq_lens=[2, 2])

    def _pooled(self, pooler):
        return pooler(self.hidden, self.fb).embeddings

    def test_flag_disables_normalization(self):
        with get_context().override_server_args(disable_normalize_embedding=True):
            pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
            self.assertFalse(pooler.normalize)
            pooled = self._pooled(pooler)

        # Un-normalized rows keep the raw hidden-state norms.
        expected = self.hidden[torch.tensor([1, 3])]
        torch.testing.assert_close(pooled, expected)


class TestPoolerEmbeddingNormalize(CustomTestCase):
    """Normalized embeddings match float32 L2 normalize cast back to dtype."""

    def setUp(self):
        torch.manual_seed(0)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)

    def _last_token_batch(self, batch, dim, dtype, dimensions=None):
        hidden = torch.randn(batch, dim).to(dtype)
        fb = _make_forward_batch(
            extend_seq_lens=[1] * batch,
            dimensions=dimensions,
        )
        return hidden, fb

    def _assert_matches_fp32_reference(self, actual, source):
        expected = _fp32_normalized_reference(source)
        self.assertEqual(actual.dtype, source.dtype)
        self.assertTrue(torch.equal(actual, expected))
        actual_norms = actual.float().norm(dim=-1)
        expected_norms = expected.float().norm(dim=-1)
        torch.testing.assert_close(actual_norms, expected_norms, rtol=0, atol=0)

    def test_half_precision_high_dim_matches_fp32_reference(self):
        # Native bf16/fp16 normalize accumulates the L2 reduction in the model
        # dtype, so high-dim rows miss the float32-normalized reference.
        for dtype in (torch.bfloat16, torch.float16):
            for dim in (1024, 4096):
                with self.subTest(dtype=dtype, dim=dim):
                    hidden, fb = self._last_token_batch(32, dim, dtype)
                    out = self.pooler(hidden, fb).embeddings
                    self._assert_matches_fp32_reference(out, hidden)

    def test_half_precision_list_branch_matches_fp32_reference(self):
        # Ragged matryoshka dims take Pooler's list-of-tensors normalize path.
        dimensions = [1024, 512, 4096]
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                hidden, fb = self._last_token_batch(
                    len(dimensions), 4096, dtype, dimensions=dimensions
                )
                out = self.pooler(hidden, fb).embeddings
                self.assertIsInstance(out, list)
                for actual, row, dim in zip(out, hidden, dimensions):
                    self._assert_matches_fp32_reference(actual, row[:dim])

    def test_float32_normalize_unchanged(self):
        hidden, fb = self._last_token_batch(16, 1024, torch.float32)
        out = self.pooler(hidden, fb).embeddings
        expected = F.normalize(hidden, p=2, dim=-1)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, expected))

        dimensions = [1024, 256]
        hidden, fb = self._last_token_batch(
            2, 1024, torch.float32, dimensions=dimensions
        )
        out = self.pooler(hidden, fb).embeddings
        self.assertIsInstance(out, list)
        for actual, row, dim in zip(out, hidden, dimensions):
            expected = F.normalize(row[:dim], p=2, dim=-1)
            self.assertTrue(torch.equal(actual, expected))

    def test_zero_vector_normalize_is_finite(self):
        # F.normalize's default eps=1e-12 underflows in float16, which yields
        # NaNs unless the reduction runs in float32.
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                hidden = torch.zeros(4, 1024, dtype=dtype)
                fb = _make_forward_batch(extend_seq_lens=[1, 1, 1, 1])
                out = self.pooler(hidden, fb).embeddings
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.equal(out, torch.zeros_like(out)))

                dimensions = [1024, 512, 256, 128]
                fb = _make_forward_batch(
                    extend_seq_lens=[1, 1, 1, 1], dimensions=dimensions
                )
                out = self.pooler(hidden, fb).embeddings
                self.assertIsInstance(out, list)
                for actual, dim in zip(out, dimensions):
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertTrue(torch.equal(actual, torch.zeros(dim, dtype=dtype)))


if __name__ == "__main__":
    unittest.main()
