"""The torch sampler's bounded sort and in-place prefix sum must stay bit-exact
against the allocating reference forms."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import publish_sampling_context
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.layers.sampler import (
    Sampler,
    sampling_from_probs_torch,
    top_k_top_p_min_p_filter_sorted_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL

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


class TestDegenerateRowMultinomialFallback(CustomTestCase):
    """Rows whose logits were completely masked to -inf produce all-NaN softmax
    rows and must fall back cleanly without raising in torch.multinomial."""

    def test_all_masked_rows_do_not_crash_torch_sampling(self):
        logits = torch.tensor(
            [
                [-100.0, 4.0, -100.0, -100.0],
                [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
                [-100.0, -100.0, -100.0, 6.0],
            ],
            dtype=torch.float32,
        )
        probs = torch.softmax(logits, dim=-1)
        top_ks = torch.tensor([2, 2, TOP_K_ALL], dtype=torch.int32)
        top_ps = torch.tensor([0.9, 0.9, 0.9], dtype=torch.float32)
        min_ps = torch.tensor([0.0, 0.05, 0.0], dtype=torch.float32)
        positions = torch.zeros(3, dtype=torch.int64)

        for max_top_k in (None, 2):
            for seeds in (None, torch.tensor([11, 22, 33], dtype=torch.int64)):
                ids, weights, _, selected = top_k_top_p_min_p_sampling_from_probs_torch(
                    probs.clone(),
                    top_ks,
                    top_ps,
                    min_ps,
                    True,
                    seeds,
                    positions,
                    return_filtered_probs=True,
                    max_top_k=max_top_k,
                )
                self.assertEqual(int(ids[0]), 1)
                self.assertIn(int(ids[1]), range(4))
                self.assertEqual(int(ids[2]), 3)
                self.assertTrue(torch.all(weights[1] == 0.0))
                self.assertEqual(float(selected[1]), 0.0)

        # Default Gumbel path skips full-vocab nan_to_num_ / clamp_min_.
        gumbel_probs = probs.clone()
        with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(True):
            simple_ids = sampling_from_probs_torch(gumbel_probs, None, positions)
        self.assertEqual(int(simple_ids[0]), 1)
        self.assertIn(int(simple_ids[1]), range(4))
        self.assertEqual(int(simple_ids[2]), 3)
        self.assertTrue(torch.isnan(gumbel_probs[1]).all())

        # Multinomial fallback path sanitizes in place and restores zero weights.
        multinomial_probs = probs.clone()
        with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False):
            fallback_ids = sampling_from_probs_torch(multinomial_probs, None, positions)
        self.assertEqual(int(fallback_ids[0]), 1)
        self.assertIn(int(fallback_ids[1]), range(4))
        self.assertEqual(int(fallback_ids[2]), 3)
        self.assertTrue(torch.all(multinomial_probs[1] == 0.0))

    def test_sampler_forward_records_and_clears_empty_sampling_rows(self):
        raw_logits = torch.tensor(
            [
                [-100.0, 4.0, -100.0, -100.0],
                [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
                [-100.0, -100.0, -100.0, 6.0],
            ],
            dtype=torch.float32,
        )
        positions = torch.zeros(3, dtype=torch.int64)
        publish_sampling_context(self, sampling_backend="pytorch")
        with rc.get_parallel().override(tp_group=SimpleNamespace(device_group=None)):
            sampler = Sampler()

            # Sampled batch with edits_logits=True records empty_sampling_rows.
            edited_info = SamplingBatchInfo(
                vocab_size=4,
                device="cpu",
                temperatures=torch.ones((3, 1), dtype=torch.float32),
                top_ps=torch.ones(3, dtype=torch.float32),
                top_ks=torch.full((3,), TOP_K_ALL, dtype=torch.int32),
                min_ps=torch.zeros(3, dtype=torch.float32),
                facts=SamplingFacts(custom_logit_processor=True, grammar=True),
            )
            logits_output = LogitsProcessorOutput(next_token_logits=raw_logits.clone())
            with mock.patch(
                "sglang.srt.layers.sampler.sampler_softmax",
                side_effect=lambda x, t, out: out.copy_(torch.softmax(x / t, dim=-1)),
            ):
                sampler.forward(
                    logits_output, edited_info, False, None, None, positions
                )
            self.assertEqual(logits_output.empty_sampling_rows.tolist(), [0, 1, 0])

            # Reusing the same LogitsProcessorOutput on an unedited batch clears it.
            unedited_info = msgspec.structs.replace(edited_info, facts=SamplingFacts())
            logits_output.next_token_logits = torch.tensor(
                [[0.0, 5.0, 0.0, 0.0]] * 3, dtype=torch.float32
            )
            with mock.patch(
                "sglang.srt.layers.sampler.sampler_softmax",
                side_effect=lambda x, t, out: out.copy_(torch.softmax(x / t, dim=-1)),
            ):
                sampler.forward(
                    logits_output, unedited_info, False, None, None, positions
                )
            self.assertIsNone(logits_output.empty_sampling_rows)

            # Greedy batch with edits_logits=True also records empty_sampling_rows
            # and marks return_sampling_mask status INVALID on the empty row.
            greedy_info = SamplingBatchInfo(
                vocab_size=4,
                device="cpu",
                temperatures=torch.ones((3, 1), dtype=torch.float32),
                top_ps=torch.ones(3, dtype=torch.float32),
                top_ks=torch.ones(3, dtype=torch.int32),
                min_ps=torch.zeros(3, dtype=torch.float32),
                sampling_mask_batch_indices=torch.tensor([0, 1], dtype=torch.int64),
                facts=SamplingFacts(all_greedy=True, any_greedy=True, grammar=True),
            )
            greedy_out = LogitsProcessorOutput(next_token_logits=raw_logits.clone())
            with mock.patch(
                "sglang.srt.layers.sampler.sampler_argmax",
                side_effect=lambda x: x.argmax(dim=-1).to(torch.int32),
            ):
                sampler.forward(greedy_out, greedy_info, False, None, None, positions)
            self.assertEqual(greedy_out.empty_sampling_rows.tolist(), [0, 1, 0])
            self.assertEqual(
                greedy_out.sampling_mask_output.statuses.tolist(),
                [int(SamplingMaskStatus.OK), int(SamplingMaskStatus.INVALID)],
            )
            self.assertEqual(
                greedy_out.sampling_mask_output.lengths.tolist(),
                [1, 0],
            )


if __name__ == "__main__":
    unittest.main()
