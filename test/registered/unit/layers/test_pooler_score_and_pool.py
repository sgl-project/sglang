"""Unit tests for score_and_pool in sglang.srt.layers.pooler.

All tests run on CPU — no GPU required.  MIS delimiter positions are passed
via forward_batch.multi_item_delimiter_indices (pre-computed by the caller).
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from sglang.srt.layers.pooler import (
    Pooler,
    PoolingType,
    score_and_pool,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_forward_batch(
    extend_seq_lens,
    multi_item_delimiter_indices=None,
    token_indices_to_pool=None,
    return_pooled_hidden_states=False,
    is_prefill_only=True,
):
    """Build a minimal ForwardBatch stub for pooler unit tests."""
    return SimpleNamespace(
        extend_seq_lens=torch.tensor(extend_seq_lens, dtype=torch.long),
        extend_seq_lens_cpu=extend_seq_lens,
        multi_item_delimiter_indices=multi_item_delimiter_indices,
        token_indices_to_pool=token_indices_to_pool,
        dimensions=None,
        return_pooled_hidden_states=return_pooled_hidden_states,
        is_prefill_only=is_prefill_only,
    )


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

    def test_mean_pooling_isolates_requests_on_cpu(self):
        """A long prompt must not round the next request's small vector to zero."""
        pooler = Pooler(pooling_type=PoolingType.MEAN, normalize=False)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                # The short row is below half an fp32 ULP at the prefix sum.
                hidden = torch.full((4098, 2), 4.0, dtype=dtype)
                hidden[4096] = torch.tensor([0.0004, -0.0004])
                hidden[-1] = torch.nan  # tail padding
                fb = _make_forward_batch(extend_seq_lens=[4096, 1])
                pooled = pooler(hidden, fb).embeddings
                torch.testing.assert_close(pooled, hidden[[0, 4096]], atol=0, rtol=0)

    def test_mean_pooling_does_not_propagate_nonfinite_requests_on_cpu(self):
        """A NaN in one prompt must not invalidate a later prompt's embedding."""
        pooler = Pooler(pooling_type=PoolingType.MEAN, normalize=False)
        values = torch.tensor([torch.nan, 1.0, 3.0, 7.0, torch.nan])
        hidden = values[:, None].repeat(1, 128)
        for lengths, expected in (([2, 2], 5.0), ([1, 3], 11.0 / 3)):
            with self.subTest(lengths=lengths):
                fb = _make_forward_batch(extend_seq_lens=lengths)
                pooled = pooler(hidden, fb).embeddings
                self.assertTrue(pooled[0].isnan().all())
                torch.testing.assert_close(pooled[1], torch.full((128,), expected))

    def test_mean_pooling_zero_length_padding_on_cpu(self):
        """Empty segments return zeros without reading a neighbor or tail padding."""
        pooler = Pooler(pooling_type=PoolingType.MEAN, normalize=False)
        values = torch.tensor([1.0, 3.0, 7.0, torch.nan])
        hidden = values[:, None].repeat(1, 128)
        for lengths, expected in (
            ([2, 0, 1], [2.0, 0.0, 7.0]),
            ([0, 0], [0.0, 0.0]),
            ([], []),
        ):
            with self.subTest(lengths=lengths):
                fb = _make_forward_batch(extend_seq_lens=lengths)
                pooled = pooler(hidden, fb).embeddings
                reference = torch.tensor(expected).view(-1, 1).expand(-1, 128)
                torch.testing.assert_close(pooled, reference)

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


if __name__ == "__main__":
    unittest.main()
