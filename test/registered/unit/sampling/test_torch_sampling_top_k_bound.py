"""The torch sampler's bounded sort, in-place prefix sum, and identity renormalization
skips must stay bit-exact against the allocating reference forms."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import (
    Sampler,
    top_k_top_p_min_p_filter_sorted_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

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


def _min_p_info(need_top_p: bool, need_top_k: bool) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        device="cpu",
        top_ps=torch.full((BATCH_SIZE,), 0.9 if need_top_p else 1.0),
        top_ks=torch.full(
            (BATCH_SIZE,), 16 if need_top_k else TOP_K_ALL, dtype=torch.int32
        ),
        min_ps=torch.full((BATCH_SIZE,), 0.05),
        facts=SamplingFacts(
            need_top_p=need_top_p, need_top_k=need_top_k, need_min_p=True
        ),
    )


class TestMinPIdentityRenormSkip(CustomTestCase):
    """The flashinfer min-p branch must renormalize only when a row asks for it."""

    def test_only_requested_renorms_run(self):
        probs = _probs(seed=0)
        positions = torch.zeros(BATCH_SIZE, dtype=torch.int64)
        flashinfer_exec = SimpleNamespace(
            kernel=SimpleNamespace(sampling_backend="flashinfer")
        )
        for need_top_p, need_top_k in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(need_top_p=need_top_p, need_top_k=need_top_k):
                calls = []

                def _record(_probs, _limits, name):
                    calls.append(name)
                    return _probs

                captured = {}

                def _min_p(_probs, min_ps):
                    captured["probs"] = _probs
                    return torch.zeros(BATCH_SIZE, dtype=torch.int32)

                with (
                    mock.patch.object(
                        sampler_module, "get_exec", return_value=flashinfer_exec
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_p_renorm_prob",
                        mock.Mock(side_effect=lambda p, t: _record(p, t, "top_p")),
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_k_renorm_prob",
                        mock.Mock(side_effect=lambda p, t: _record(p, t, "top_k")),
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module, "min_p_sampling_from_probs", _min_p, create=True
                    ),
                ):
                    Sampler.__new__(Sampler)._sample_from_probs(
                        probs,
                        _min_p_info(need_top_p, need_top_k),
                        positions,
                        simple_sampling_case=False,
                    )

                expected = []
                if need_top_p:
                    expected.append("top_p")
                if need_top_k:
                    expected.append("top_k")
                self.assertEqual(calls, expected)
                self.assertTrue(torch.equal(captured["probs"], probs))
                if not expected:
                    # No renorm means no full [B, V] copy: min-p sees the input.
                    self.assertIs(captured["probs"], probs)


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


def _cpu_seeded_sampling_available() -> bool:
    """Whether the CPU murmur hash that seeded sampling needs is registered."""
    try:
        import sgl_kernel  # noqa: F401

        torch.ops.sgl_kernel.murmur_hash32_cpu.default
    except Exception:
        return False
    return True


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

    @unittest.skipUnless(
        _cpu_seeded_sampling_available(), "needs sgl_kernel's CPU murmur hash"
    )
    def test_seeded_ids_match_with_and_without_filtered_probs(self):
        probs = _probs(seed=11)
        seeds = torch.arange(BATCH_SIZE, dtype=torch.int64) + 7
        plain = self._sample(probs, seeds, False)
        filtered, _, _, _ = self._sample(probs, seeds, True)
        self.assertEqual(plain.dtype, torch.int32)
        self.assertEqual(filtered.dtype, torch.int32)
        self.assertTrue(torch.equal(plain, filtered))


class TestSamplingMaskTopKBounds(CustomTestCase):
    def test_mixed_top_k_capture_bounds_renorm_without_mutating_request(self):
        """A finite-k peer must not send TOP_K_ALL to a capture renorm operator."""
        enter_scope(self, published_topology())
        enter_scope(
            self,
            get_parallel().override(tp_group=SimpleNamespace(device_group=None)),
        )
        sampler = Sampler()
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
                    facts=SamplingFacts.from_top_ks(
                        2, TOP_K_ALL, need_top_p=True, need_min_p=need_min_p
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

    def test_top_k_clamp_skipped_when_unneeded(self):
        """Skip top-k clamp on pure top-p batches and when finite max_top_k fits vocab."""
        enter_scope(self, published_topology())
        enter_scope(
            self,
            get_parallel().override(tp_group=SimpleNamespace(device_group=None)),
        )
        sampler = Sampler()
        probs = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])

        for label, top_k_vals, need_min_p in (
            ("top_p_only", [TOP_K_ALL, TOP_K_ALL], False),
            ("finite_k_no_min_p", [2, 3], False),
            ("finite_k_with_min_p", [2, 3], True),
        ):
            with self.subTest(case=label):
                top_ks = torch.tensor(top_k_vals, dtype=torch.int32)
                info = SimpleNamespace(
                    sampling_mask_batch_indices=torch.tensor([0, 1]),
                    sampling_seeds=None,
                    top_ks=top_ks,
                    top_ps=torch.tensor([0.7, 0.8]),
                    min_ps=torch.tensor([0.0, 0.1 if need_min_p else 0.0]),
                    facts=SamplingFacts.from_top_ks(
                        min(top_k_vals),
                        max(top_k_vals),
                        need_top_p=True,
                        need_min_p=need_min_p,
                    ),
                )
                seen_top_ks = []

                def record_renorm(values, ks):
                    seen_top_ks.append(ks)
                    return values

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
                        "_select_sampling_mask_rows",
                        wraps=sampler_module._select_sampling_mask_rows,
                    ) as select_rows,
                    mock.patch.object(
                        sampler_module,
                        "top_k_renorm_prob",
                        side_effect=record_renorm,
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
                if label == "top_p_only":
                    self.assertEqual(seen_top_ks, [])
                    self.assertTrue(
                        all(
                            call.args[0] is not top_ks
                            for call in select_rows.call_args_list
                        )
                    )
                else:
                    self.assertEqual(len(seen_top_ks), 1)
                    # Unclamped tensor identity proves no clamp copy was launched.
                    self.assertIs(seen_top_ks[0], top_ks)
                self.assertEqual(capture.weights.shape, (2, probs.shape[-1]))


if __name__ == "__main__":
    unittest.main()
