"""Top-k operator bounds and bounded-sort equivalence for sampling."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import (
    Sampler,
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

    def test_return_filtered_probs_keeps_full_sort(self):
        probs = _probs(seed=0)
        top_ks = torch.full((BATCH_SIZE,), 20, dtype=torch.int32)

        _, filtered_probs, token_ids, _ = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            top_ks,
            torch.ones(BATCH_SIZE),
            torch.zeros(BATCH_SIZE),
            False,
            None,
            torch.zeros(BATCH_SIZE, dtype=torch.int64),
            return_filtered_probs=True,
            max_top_k=20,
        )
        self.assertEqual(filtered_probs.shape[-1], VOCAB_SIZE)
        self.assertEqual(token_ids.shape[-1], VOCAB_SIZE)


class TestSamplingMaskTopKBounds(CustomTestCase):
    def test_mixed_top_k_capture_bounds_renorm_without_mutating_request(self):
        """A finite-k peer must not send TOP_K_ALL to a capture renorm operator."""
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        probs = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])

        def bounded_renorm(values, top_ks):
            self.assertTrue(
                bool(((top_ks >= 1) & (top_ks <= values.shape[-1])).all()),
                "renorm received a top-k outside vocabulary bounds",
            )
            # This boundary checks kernel arguments; native distribution
            # equivalence remains covered by TestSamplingMaskCapture.
            return values

        for need_min_p in (False, True):
            with self.subTest(need_min_p=need_min_p):
                info = SimpleNamespace(
                    sampling_mask_batch_indices=torch.tensor([0]),
                    sampling_seeds=None,
                    top_ks=torch.tensor([TOP_K_ALL, 2], dtype=torch.int32),
                    top_ps=torch.tensor([0.7, 0.8]),
                    min_ps=torch.tensor([0.0, 0.1 if need_min_p else 0.0]),
                    facts=SimpleNamespace(
                        need_top_k=True, need_top_p=True, need_min_p=need_min_p
                    ),
                )
                with (
                    mock.patch.object(
                        sampler_module,
                        "get_exec",
                        return_value=SimpleNamespace(
                            kernel=SimpleNamespace(sampling_backend="flashinfer")
                        ),
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_k_renorm_prob",
                        side_effect=bounded_renorm,
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_p_renorm_prob",
                        side_effect=lambda values, ps: values,
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_k_top_p_sampling_from_probs",
                        side_effect=lambda values, *a, **kw: values.argmax(-1),
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module,
                        "min_p_sampling_from_probs",
                        side_effect=lambda values, *a, **kw: values.argmax(-1),
                        create=True,
                    ),
                ):
                    _, capture = sampler._sample_from_probs(
                        probs.clone(), info, torch.zeros(2, dtype=torch.int64), False
                    )
                self.assertEqual(info.top_ks.tolist(), [TOP_K_ALL, 2])
                self.assertEqual(capture.weights.shape, (1, probs.shape[-1]))


if __name__ == "__main__":
    unittest.main()
