"""The bounded top-k sort in the torch sampler must match the full vocabulary sort."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch

from sglang.srt.layers.sampler import top_k_top_p_min_p_sampling_from_probs_torch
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

    def test_sampling_mask_capture_preserves_ordered_positive_support(self):
        distinct = [0.41, 0.22, 0.16, 0.11, 0.07, 0.03]
        tied = [0.40, 0.18, 0.18, 0.04, 0.18, 0.02]
        cases = (
            ("strict", [distinct], [4], [0.48], [0.0], False, True),
            ("min_p", [distinct], [4], [0.99], [0.4], False, True),
            (
                "top_k_tie",
                [tied, distinct],
                [2, 3],
                [1.0, 1.0],
                [0.0, 0.0],
                False,
                False,
            ),
            ("top_p_tie", [tied], [4], [0.48], [0.0], False, False),
            ("top_p_excludes_ties", [tied], [4], [0.3], [0.0], False, True),
            ("min_p_excludes_ties", [tied], [4], [1.0], [0.6], False, True),
            ("top_p_margin", [distinct], [4], [0.63], [0.0], False, False),
            ("seeded", [distinct], [4], [0.48], [0.0], True, False),
        )
        for name, rows, ks, ps, mins, seeded, use_prefix in cases:
            with self.subTest(case=name):
                probs = torch.tensor(rows, dtype=torch.float32)
                top_ks = torch.tensor(ks, dtype=torch.int32)
                top_ps = torch.tensor(ps, dtype=torch.float32)
                min_ps = torch.tensor(mins, dtype=torch.float32)
                seeds = torch.zeros(len(rows), dtype=torch.int64) if seeded else None
                positions = torch.zeros(len(rows), dtype=torch.int64)

                def run(limit):
                    return top_k_top_p_min_p_sampling_from_probs_torch(
                        probs.clone(),
                        top_ks,
                        top_ps,
                        min_ps,
                        any(mins),
                        seeds,
                        positions,
                        return_filtered_probs=True,
                        max_top_k=limit,
                    )

                with (
                    mock.patch(
                        "torch.multinomial",
                        side_effect=lambda p, **_: p.argmax(-1, keepdim=True),
                    ),
                    mock.patch(
                        "sglang.srt.layers.sampler.multinomial_with_seed",
                        side_effect=lambda logp, *_: logp.argmax(-1, keepdim=True),
                    ),
                ):
                    original = run(None)
                    candidate = run(max(ks))
                self.assertEqual(
                    candidate[1].size(1), max(ks) if use_prefix else probs.size(1)
                )
                for a, b in zip(
                    (original[0], original[3]), (candidate[0], candidate[3])
                ):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for ref_weights, ref_ids, weights, ids in zip(
                    original[1], original[2], candidate[1], candidate[2]
                ):
                    torch.testing.assert_close(
                        ref_ids[ref_weights > 0], ids[weights > 0], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        ref_weights[ref_weights > 0],
                        weights[weights > 0],
                        rtol=0,
                        atol=0,
                    )


if __name__ == "__main__":
    unittest.main()
