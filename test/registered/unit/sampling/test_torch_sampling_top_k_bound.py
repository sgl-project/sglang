"""The torch sampler's bounded sort and in-place prefix sum must stay bit-exact
against the allocating reference forms."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.sampler import (
    sampling_from_probs_torch,
    top_k_top_p_min_p_filter_sorted_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.test_utils import CustomTestCase

VOCAB_SIZE = 4096
BATCH_SIZE = 8


def _probs(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.softmax(
        torch.randn(BATCH_SIZE, VOCAB_SIZE, generator=gen) * 3.0, dim=-1
    )


def _run(probs, top_ks, top_ps, min_ps, need_min_p, max_top_k):
    """Return (token ids, the weights handed to multinomial).

    multinomial is replaced by argmax so both sorts can be compared on the same draw.
    """
    seen = {}

    def _argmax(weights, num_samples):
        seen["weights"] = weights.clone()
        return weights.argmax(dim=-1, keepdim=True)

    with mock.patch("torch.multinomial", side_effect=_argmax):
        token_ids = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            top_ks,
            top_ps,
            min_ps,
            need_min_p,
            None,
            torch.zeros(BATCH_SIZE, dtype=torch.int64),
            max_top_k=max_top_k,
        )
    return token_ids, seen["weights"]


class TestTorchSamplingTopKBound(CustomTestCase):
    def test_bounded_sort_matches_full_sort(self):
        cases = (
            # (top_ks, top_ps, min_ps, need_min_p)
            ([20] * BATCH_SIZE, [1.0] * BATCH_SIZE, [0.0] * BATCH_SIZE, False),
            (
                [1, 2, 5, 20, 50, 100, 7, 64],
                [1.0] * BATCH_SIZE,
                [0.0] * BATCH_SIZE,
                False,
            ),
            ([20] * BATCH_SIZE, [0.95, 0.5, 0.8, 1.0] * 2, [0.0] * BATCH_SIZE, False),
            ([40] * BATCH_SIZE, [0.9] * BATCH_SIZE, [0.0, 0.05] * 4, True),
        )
        for i, (top_ks, top_ps, min_ps, need_min_p) in enumerate(cases):
            with self.subTest(case=i):
                probs = _probs(seed=i)
                top_ks = torch.tensor(top_ks, dtype=torch.int32)
                top_ps = torch.tensor(top_ps, dtype=torch.float32)
                min_ps = torch.tensor(min_ps, dtype=torch.float32)
                max_top_k = int(top_ks.max())

                full_ids, full_weights = _run(
                    probs, top_ks, top_ps, min_ps, need_min_p, max_top_k=None
                )
                bounded_ids, bounded_weights = _run(
                    probs, top_ks, top_ps, min_ps, need_min_p, max_top_k=max_top_k
                )

                self.assertEqual(full_weights.shape[-1], VOCAB_SIZE)
                self.assertEqual(bounded_weights.shape[-1], max_top_k)
                self.assertTrue(torch.all(full_weights[:, max_top_k:] == 0))
                torch.testing.assert_close(
                    bounded_weights, full_weights[:, :max_top_k], rtol=0, atol=0
                )
                torch.testing.assert_close(bounded_ids, full_ids, rtol=0, atol=0)

    def test_return_filtered_probs_matches_full_sort_prefix(self):
        probs = _probs(seed=0)
        top_ks = torch.full((BATCH_SIZE,), 20, dtype=torch.int32)

        def capture(max_top_k):
            _, weights, token_ids, _ = top_k_top_p_min_p_sampling_from_probs_torch(
                probs.clone(),
                top_ks,
                torch.full((BATCH_SIZE,), 0.9),
                torch.zeros(BATCH_SIZE),
                False,
                None,
                torch.zeros(BATCH_SIZE, dtype=torch.int64),
                return_filtered_probs=True,
                max_top_k=max_top_k,
            )
            return weights, token_ids

        full_weights, full_token_ids = capture(None)
        weights, token_ids = capture(20)
        self.assertEqual(weights.shape[-1], 20)
        self.assertTrue(torch.all(full_weights[:, 20:] == 0))
        self.assertTrue(torch.equal(weights, full_weights[:, :20]))
        self.assertTrue(torch.equal(token_ids, full_token_ids[:, :20]))


def _reference_filter(probs_sort, top_ks, top_ps, min_ps, need_min_p):
    """The allocating form of the filter, which the in-place form must match."""
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[
        torch.arange(0, probs_sort.shape[-1], device=probs_sort.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0
    if need_min_p:
        min_p_thresholds = probs_sort[:, 0] * min_ps
        probs_sort[probs_sort < min_p_thresholds.view(-1, 1)] = 0.0
    return probs_sort


class TestFilterInPlacePrefixSum(CustomTestCase):
    def test_matches_the_allocating_form_bit_for_bit(self):
        sorted_probs = _probs(seed=5).sort(dim=-1, descending=True).values
        cases = (
            # (top_k, top_p, min_p, need_min_p)
            (TOP_K_ALL, 1.0, 0.0, False),
            (20, 0.9, 0.05, True),
            (TOP_K_ALL, 0.5, 0.0, False),
            (8, 1.0, 0.1, True),
        )
        for i, (top_k, top_p, min_p, need_min_p) in enumerate(cases):
            with self.subTest(case=i):
                top_ks = torch.full((BATCH_SIZE,), top_k, dtype=torch.int32)
                top_ps = torch.full((BATCH_SIZE,), top_p)
                min_ps = torch.full((BATCH_SIZE,), min_p)
                expected = _reference_filter(
                    sorted_probs.clone(), top_ks, top_ps, min_ps, need_min_p
                )
                actual = sorted_probs.clone()
                top_k_top_p_min_p_filter_sorted_probs_torch(
                    actual, top_ks, top_ps, min_ps, need_min_p
                )
                self.assertTrue(torch.equal(actual, expected))


class TestSamplingTokenIdGather(CustomTestCase):
    """Deferring the int32 cast must not change the sampled token ids."""

    TOP_KS = torch.tensor([16, 32, 4, TOP_K_ALL, 8, 64, 2, 12], dtype=torch.int32)
    TOP_PS = torch.tensor([0.9, 1.0] * 4)
    MIN_PS = torch.tensor([0.0, 0.05] * 4)

    def _sample(self, probs, seeds, return_filtered_probs):
        return top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            self.TOP_KS,
            self.TOP_PS,
            self.MIN_PS,
            True,
            seeds,
            torch.arange(BATCH_SIZE, dtype=torch.int64),
            return_filtered_probs=return_filtered_probs,
        )

    def test_unseeded_ids_match_with_and_without_filtered_probs(self):
        probs = _probs(seed=7)
        torch.manual_seed(99)
        plain = self._sample(probs, None, False)
        torch.manual_seed(99)
        filtered, _, probs_idx, _ = self._sample(probs, None, True)
        self.assertEqual(plain.dtype, torch.int32)
        self.assertEqual(probs_idx.dtype, torch.int32)
        self.assertTrue(torch.equal(plain, filtered))


class TestInvalidProbabilityRows(CustomTestCase):
    """Rows left with no valid token (e.g. grammar + logit processor masking every
    token to -inf before softmax) must fall back to token 0 instead of raising in
    torch.multinomial and crashing the scheduler."""

    @staticmethod
    def _mixed_probs() -> torch.Tensor:
        logits = torch.full((5, 16), -float("inf"), dtype=torch.float32)
        logits[3, 7] = 10.0
        probs = torch.softmax(logits, dim=-1)  # row 0..2,4 are all NaN
        probs[1].zero_()  # all zeros
        probs[2] = torch.zeros(16)
        probs[2, 3] = -0.5  # negative entry surviving full top_k/top_p
        probs[2, 4] = 0.5
        probs[4] = torch.zeros(16)
        probs[4, 2] = float("inf")  # inf entry
        return probs

    def test_top_k_top_p_sanitizes_invalid_rows_without_touching_valid_rows(self):
        probs = self._mixed_probs()
        batch = probs.shape[0]
        ids = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            torch.full((batch,), 16, dtype=torch.int32),
            torch.full((batch,), 1.0),
            torch.zeros(batch),
            False,
            None,
            torch.zeros(batch, dtype=torch.int64),
            max_top_k=None,
        )
        self.assertEqual(ids.tolist(), [0, 0, 0, 7, 0])

    def test_return_filtered_probs_preserves_invalid_weights(self):
        probs = self._mixed_probs()
        batch = probs.shape[0]
        ids, weights, _, selected_weight = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            torch.full((batch,), 16, dtype=torch.int32),
            torch.full((batch,), 1.0),
            torch.zeros(batch),
            False,
            None,
            torch.zeros(batch, dtype=torch.int64),
            return_filtered_probs=True,
        )
        self.assertEqual(ids.tolist(), [0, 0, 0, 7, 0])
        self.assertTrue(torch.isnan(weights[0]).all())
        self.assertTrue(torch.isnan(selected_weight[0]))
        self.assertEqual(weights[1].sum().item(), 0.0)
        self.assertEqual(selected_weight[1].item(), 0.0)
        self.assertAlmostEqual(selected_weight[3].item(), 1.0, places=5)

    def test_simple_sampling_sanitizes_without_mutating_input(self):
        probs = self._mixed_probs()
        original = probs.clone()
        with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False):
            ids = sampling_from_probs_torch(probs)
        self.assertEqual(ids.tolist(), [0, 0, 0, 7, 0])
        self.assertTrue(torch.equal(probs.isnan(), original.isnan()))
        self.assertTrue(torch.equal(probs[3], original[3]))


if __name__ == "__main__":
    unittest.main()
