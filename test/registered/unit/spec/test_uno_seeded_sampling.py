import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.sampling.murmur_hash import (
    murmur_hash32,
    murmur_hash32_rowwise,
)
from sglang.srt.sampling.sampling_params_pool import _any_row_with_seed
from sglang.srt.speculative.spec_utils import fast_sample
from sglang.srt.speculative.uno_utils import (
    UnoDraftDistribution,
    _sample_from_probs,
    _sample_from_support,
    _uno_verify_coins,
    build_uno_draft_input,
    run_uno_sampling,
    sample_uno_candidates,
    sample_uno_clean_root,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestUnoSeededSampling(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.seeds = torch.tensor([7, -5, 1234], device="cuda", dtype=torch.int64)
        self.frontiers = torch.tensor([8, 127, 900], device="cuda")
        self.roots = torch.tensor([3, 4, 5], device="cuda")
        self.positions = self.frontiers[:, None] + torch.arange(4, device="cuda")
        self.probs = torch.tensor([0.1, 0.2, 0.3, 0.4], device="cuda")
        self.probs = self.probs.expand(3, 4, 4).contiguous()

    def _sample(self, rows):
        seeds = self.seeds[rows]
        frontiers = self.frontiers[rows]
        noise = build_uno_draft_input(
            seed_tokens=self.roots[rows],
            forward_width=4,
            vocab_size=1009,
            sampling_seeds=seeds,
            committed_frontiers=frontiers,
        )
        proposals = _sample_from_probs(self.probs[rows], seeds, self.positions[rows])
        coins, final = _uno_verify_coins(
            proposals, SimpleNamespace(sampling_seeds=seeds), frontiers
        )
        return noise, proposals, coins, final

    def test_seeded_draws_are_independent_of_batch_and_global_rng(self):
        rng = torch.cuda.get_rng_state()
        reference = self._sample(slice(None))
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        torch.rand(1000, device="cuda")
        for permutation in ([2, 0, 1], [1], [2, 1]):
            actual = self._sample(permutation)
            for expected, observed in zip(reference, actual):
                self.assertTrue(torch.equal(expected[permutation], observed))
        self.assertTrue(torch.equal(reference[0][:, 0], self.roots))
        self.assertTrue(bool((reference[2] < 1).all()))
        self.assertTrue(bool((reference[2] >= 0).all()))
        self.assertTrue(bool((reference[3] < 1).all()))

        self.seeds = self.seeds + 1
        changed_seed = self._sample(slice(None))
        self.assertFalse(torch.equal(reference[0], changed_seed[0]))
        self.assertFalse(torch.equal(reference[2], changed_seed[2]))
        self.frontiers = self.frontiers + 1
        self.positions = self.positions + 1
        changed_position = self._sample(slice(None))
        self.assertFalse(torch.equal(changed_seed[0], changed_position[0]))
        self.assertFalse(torch.equal(changed_seed[2], changed_position[2]))

    def test_request_seed_reaches_uno_with_deterministic_mode_disabled(self):
        has_seed = np.array([True, False])
        top_ks = np.array([4, 1])
        module = "sglang.srt.sampling.sampling_params_pool"
        with patch(
            f"{module}.get_spec",
            return_value=SimpleNamespace(speculative_algorithm="UNO"),
        ):
            self.assertTrue(_any_row_with_seed(has_seed, top_ks))
            self.assertFalse(_any_row_with_seed(has_seed, np.ones(2)))
        with (
            patch(
                f"{module}.get_spec",
                return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
            ),
            patch(f"{module}.print_warning_once") as warning,
        ):
            self.assertFalse(_any_row_with_seed(has_seed, top_ks))
            warning.assert_called_once()

    def test_seeded_categorical_distribution(self):
        size = 32768
        seeds = torch.arange(size, device="cuda", dtype=torch.int64)
        positions = torch.full((size, 1), 42, device="cuda")
        probs = self.probs[:1, :1].expand(size, 1, 4).contiguous()
        samples = _sample_from_probs(probs, seeds, positions).flatten()
        observed = torch.bincount(samples, minlength=4).float() / size
        expected = probs[0, 0]
        tolerance = 5 * torch.sqrt(expected * (1 - expected) / size)
        self.assertTrue(bool(((observed - expected).abs() < tolerance).all()))

    def test_rowwise_hashes_match_dense_vocabulary_ids(self):
        ids = torch.tensor([[4, 0, 17], [6, 3, 6], [17, 12, 4]], device="cuda")
        seeds = self.seeds.to(torch.uint64)
        positions = self.frontiers.to(torch.uint64)
        dense = murmur_hash32(seeds, positions, torch.arange(18, device="cuda"))
        compact = murmur_hash32_rowwise(seeds, positions, ids)
        self.assertTrue(
            torch.equal(compact.to(torch.int64), dense.to(torch.int64).gather(-1, ids))
        )

    def test_seeded_rejection_recovers_target_distribution(self):
        size = 32768
        seeds = torch.arange(size, device="cuda", dtype=torch.int64)
        frontiers = torch.full_like(seeds, 42)
        target = torch.tensor([0.1, 0.2, 0.3, 0.4], device="cuda")
        draft = target.flip(0)
        p = target.expand(size, 2, 4).contiguous()
        q = draft.expand(size, 1, 4).contiguous()
        proposed = _sample_from_probs(q, seeds, frontiers[:, None] + 1)
        candidates = torch.cat((torch.zeros_like(proposed), proposed), dim=1)
        info = SimpleNamespace(sampling_seeds=seeds)
        with patch(
            "sglang.srt.speculative.uno_utils._build_dense_probs", return_value=p
        ):
            result = run_uno_sampling(
                candidates=candidates,
                next_token_logits=p.log().flatten(0, 1),
                sampling_info=info,
                committed_frontiers=frontiers,
                draft_distribution=UnoDraftDistribution(probs=q),
                max_top_k=4,
            )
        emitted = result.output_ids[:, 1]
        observed = torch.bincount(emitted, minlength=4).float() / size
        tolerance = 5 * torch.sqrt(target * (1 - target) / size)
        self.assertTrue(bool(((observed - target).abs() < tolerance).all()))
        expected_accept = torch.minimum(target, draft).sum()
        actual_accept = (result.accept_lens - 2).float().mean()
        self.assertLess(
            float((actual_accept - expected_accept).abs()),
            float(5 * torch.sqrt(expected_accept * (1 - expected_accept) / size)),
        )

        # Compact supports need not be logit- or token-ID ordered. Seeded
        # correction samples should visit their token IDs in dense order.
        support_ids = torch.tensor([3, 0, 2, 1], device="cuda").expand_as(p)
        q_ids = support_ids[:, :1]
        with patch(
            "sglang.srt.speculative.uno_utils._build_sparse_target_support",
            return_value=(support_ids, p.gather(-1, support_ids)),
        ):
            sparse_result = run_uno_sampling(
                candidates=candidates,
                next_token_logits=p.log().flatten(0, 1),
                sampling_info=info,
                committed_frontiers=frontiers,
                draft_distribution=UnoDraftDistribution(q.gather(-1, q_ids), q_ids),
                max_top_k=4,
            )
        self.assertTrue(torch.equal(result.accept_lens, sparse_result.accept_lens))
        self.assertTrue(torch.equal(result.output_ids, sparse_result.output_ids))

    def test_seeded_candidates_use_vocabulary_ids_for_every_top_k(self):
        sampling_info = SimpleNamespace(sampling_seeds=self.seeds)
        logits = self.probs.log()
        support_ids = torch.tensor([3, 0, 2, 1], device="cuda").expand_as(self.probs)
        support_probs = self.probs.gather(-1, support_ids)
        with (
            patch(
                "sglang.srt.speculative.uno_utils._build_sparse_target_support",
                return_value=(support_ids, support_probs),
            ),
            patch(
                "sglang.srt.speculative.uno_utils._build_dense_probs",
                return_value=self.probs,
            ),
        ):
            small, small_q = sample_uno_candidates(
                draft_logits=logits,
                sampling_info=sampling_info,
                max_top_k=4,
                positions=self.positions,
            )
            large, large_q = sample_uno_candidates(
                draft_logits=logits,
                sampling_info=sampling_info,
                max_top_k=256,
                positions=self.positions,
            )
        self.assertTrue(torch.equal(small, large))
        reconstructed = torch.zeros_like(large_q.probs)
        reconstructed.scatter_(-1, small_q.token_ids, small_q.probs)
        self.assertTrue(torch.equal(reconstructed, large_q.probs))
        with patch(
            "sglang.srt.speculative.uno_utils._build_sparse_target_support",
            return_value=(support_ids[:, :1], support_probs[:, :1]),
        ):
            root = sample_uno_clean_root(
                seed_tokens=self.roots,
                draft_logits=logits,
                sampling_info=sampling_info,
                max_top_k=4,
                positions=self.positions[:, :1],
            )
        self.assertTrue(torch.equal(root, small[:, 0]))

    def test_unseeded_noise_and_coins_keep_existing_rng_sequence(self):
        torch.manual_seed(9)
        expected_noise = torch.randint(1009, (3, 3), device="cuda")
        expected_coins = torch.rand((3, 4), device="cuda")
        expected_final = torch.rand((3,), device="cuda")
        torch.manual_seed(9)
        actual_noise = build_uno_draft_input(
            seed_tokens=self.roots, forward_width=4, vocab_size=1009
        )
        coins, final = _uno_verify_coins(
            actual_noise, SimpleNamespace(sampling_seeds=None), self.frontiers
        )
        self.assertTrue(torch.equal(actual_noise[:, 1:], expected_noise))
        self.assertTrue(torch.equal(coins, expected_coins))
        self.assertTrue(torch.equal(final, expected_final))

        ids = torch.tensor([5, 2, 9, 0], device="cuda").expand_as(self.probs)
        torch.manual_seed(9)
        _, reference_offsets = fast_sample(self.probs.flatten(0, 1))
        expected = ids.gather(-1, reference_offsets.reshape(3, 4, 1)).squeeze(-1)
        torch.manual_seed(9)
        self.assertTrue(torch.equal(_sample_from_support(ids, self.probs), expected))


if __name__ == "__main__":
    unittest.main()
