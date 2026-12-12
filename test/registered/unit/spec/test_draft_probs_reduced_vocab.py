"""Unit tests for EAGLE3 rejection sampling with a reduced (hot) draft vocabulary.

The draft head emits ``draft_vocab_size`` columns and ``hot_token_id`` maps them
onto target token ids, so ``q`` has to be lifted to the target vocabulary before
the chain kernel -- which indexes ``q`` by target token id -- can read it.
``eagle_utils`` rejects a ``draft_probs`` whose last dim does not match
``target_probs``, so the width contract is what these tests pin down.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_utils import scatter_draft_probs_to_target_vocab
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestScatterDraftProbsToTargetVocab(CustomTestCase):
    def setUp(self):
        self.target_vocab = 16
        self.hot_token_id = torch.tensor([1, 3, 4, 9, 15], dtype=torch.int64)
        self.draft_vocab = self.hot_token_id.numel()

    def test_hot_columns_land_on_their_target_ids(self):
        draft_probs = torch.rand(2, 3, self.draft_vocab)
        draft_probs /= draft_probs.sum(-1, keepdim=True)

        out = scatter_draft_probs_to_target_vocab(
            draft_probs, self.hot_token_id, self.target_vocab
        )

        self.assertEqual(out.shape, (2, 3, self.target_vocab))
        torch.testing.assert_close(out[..., self.hot_token_id], draft_probs)

    def test_non_hot_mass_is_exactly_zero(self):
        # q(x) = 0 off the hot set is the true proposal mass, not an
        # approximation: the draft can only ever propose a hot token. That is
        # what lets relu(p - q) keep the full p on non-hot tokens.
        draft_probs = torch.rand(4, 2, self.draft_vocab)
        out = scatter_draft_probs_to_target_vocab(
            draft_probs, self.hot_token_id, self.target_vocab
        )

        cold = torch.ones(self.target_vocab, dtype=torch.bool)
        cold[self.hot_token_id] = False
        self.assertEqual(out[..., cold].count_nonzero().item(), 0)

    def test_total_mass_is_preserved(self):
        draft_probs = torch.rand(3, 5, self.draft_vocab)
        draft_probs /= draft_probs.sum(-1, keepdim=True)
        out = scatter_draft_probs_to_target_vocab(
            draft_probs, self.hot_token_id, self.target_vocab
        )
        torch.testing.assert_close(out.sum(-1), torch.ones(3, 5), rtol=1e-6, atol=1e-6)

    def test_output_is_fp32_for_any_input_dtype(self):
        # The eager and CUDA-graph paths must hand the kernel the same dtype,
        # so the output dtype is pinned rather than inherited from the input.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            out = scatter_draft_probs_to_target_vocab(
                torch.rand(2, 1, self.draft_vocab, dtype=dtype),
                self.hot_token_id,
                self.target_vocab,
            )
            self.assertEqual(out.dtype, torch.float32, msg=f"input dtype {dtype}")

    def test_no_buffer_reuse_across_calls(self):
        # The returned tensor outlives the call under overlap scheduling, so a
        # cached buffer would alias across iterations.
        a = scatter_draft_probs_to_target_vocab(
            torch.zeros(1, 1, self.draft_vocab), self.hot_token_id, self.target_vocab
        )
        b = scatter_draft_probs_to_target_vocab(
            torch.ones(1, 1, self.draft_vocab), self.hot_token_id, self.target_vocab
        )
        self.assertNotEqual(a.data_ptr(), b.data_ptr())
        self.assertEqual(a.count_nonzero().item(), 0)

    def test_chain_rejection_sampling_stays_unbiased(self):
        """A truncated q does not bias the sampler, it only lowers acceptance.

        Monte-Carlo the accept test the chain kernel runs -- accept with
        ``min(1, p/q)``, otherwise resample from ``relu(p - q)`` -- with q
        supported only on the hot set, and check the emitted distribution is p.
        """
        torch.manual_seed(0)
        n = 400_000
        p = torch.rand(self.target_vocab)
        p /= p.sum()
        hot_q = torch.rand(self.draft_vocab)
        hot_q /= hot_q.sum()
        q = scatter_draft_probs_to_target_vocab(
            hot_q.view(1, 1, -1), self.hot_token_id, self.target_vocab
        ).view(-1)

        proposed = self.hot_token_id[torch.multinomial(hot_q, n, replacement=True)]
        accepted = torch.rand(n) < (p[proposed] / q[proposed]).clamp(max=1.0)

        counts = torch.zeros(self.target_vocab)
        counts.index_add_(0, proposed[accepted], torch.ones(int(accepted.sum())))
        residual = (p - q).clamp(min=0)
        residual /= residual.sum()
        n_rejected = int((~accepted).sum())
        counts.index_add_(
            0,
            torch.multinomial(residual, n_rejected, replacement=True),
            torch.ones(n_rejected),
        )

        empirical = counts / n
        standard_error = (p * (1 - p) / n).sqrt().max()
        self.assertLess(float((empirical - p).abs().max()), 4 * float(standard_error))


class TestVerifyDraftProbsVocabularyMapping(CustomTestCase):
    def make_worker(self, hot_token_id, target_vocab_size):
        worker = object.__new__(EagleDraftWorker)
        worker.hot_token_id = hot_token_id
        worker.target_worker = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=target_vocab_size)
        )
        worker._init_draft_probs_vocab_scatter()
        return worker

    def test_reduced_identity_prefix_is_expanded(self):
        """A zero-offset reduced map still needs target-width zero padding."""
        worker = self.make_worker(torch.arange(4, dtype=torch.int64), 8)
        rows = [torch.rand(2, 4) for _ in range(3)]
        tokens = torch.tensor([[0, 1, 2], [1, 2, 3]])

        out = worker._build_verify_draft_probs(rows, tokens)

        self.assertEqual(out.shape, (2, 3, 8))
        torch.testing.assert_close(out[..., :4], torch.stack(rows, dim=1))
        self.assertEqual(out[..., 4:].count_nonzero().item(), 0)

    def test_full_width_permutation_is_scattered(self):
        """A full-width permutation must not take the identity-map fast path."""
        worker = self.make_worker(torch.tensor([1, 0, 2, 3], dtype=torch.int64), 4)
        rows = [torch.rand(2, 4) for _ in range(3)]
        tokens = worker.hot_token_id[torch.tensor([[0, 1, 2], [1, 2, 3]])]

        out = worker._build_verify_draft_probs(rows, tokens)

        expected = torch.stack(rows, dim=1).scatter(
            -1,
            worker.hot_token_id.view(1, 1, -1).expand(2, 3, -1),
            torch.stack(rows, dim=1),
        )
        torch.testing.assert_close(out, expected)

    def test_chain_rows_keep_step_order(self):
        """Distinct per-step distributions must stay aligned with their tokens."""
        worker = self.make_worker(torch.arange(4, dtype=torch.int64), 4)
        rows = [torch.full((2, 4), i + 1, dtype=torch.float32) for i in range(3)]

        out = worker._build_verify_draft_probs(
            rows, torch.tensor([[0, 1, 2], [1, 2, 3]])
        )

        self.assertEqual(out[0, :, 0].tolist(), [1.0, 2.0, 3.0])


class TestVerifyDraftProbsAssert(CustomTestCase):
    """The ``q > 0`` probe in ``_build_verify_draft_probs`` under async asserts."""

    def setUp(self):
        self.worker = object.__new__(EagleDraftWorker)
        self.worker.hot_token_id = torch.tensor([1, 3, 4, 9, 15], dtype=torch.int64)
        self.worker.target_vocab_size = 16
        self.worker.draft_probs_need_vocab_scatter = True
        # Two requests, three chain slots; slot i's token is drawn from row i.
        # Distinct rows make a row permutation detectable.
        self.rows = [
            torch.full((2, 5), (i + 1) / 5, dtype=torch.float32) for i in range(3)
        ]
        self.draft_tokens = self.worker.hot_token_id[
            torch.tensor([[0, 2, 4], [1, 3, 0]])
        ]

    def test_cuda_graph_filler_rows_pass(self):
        # Capture warms up on the zeroed q buffer and replay zeroes padded rows.
        self.rows[0][1] = 0
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            out = self.worker._build_verify_draft_probs(self.rows, self.draft_tokens)
        self.assertEqual(out.shape, (2, 3, 16))

    def test_proposed_token_without_mass_fires(self):
        # Target id 2 is not hot, so its scattered q is 0 although the row has mass.
        self.draft_tokens[0, 1] = 2
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            with self.assertRaises(RuntimeError):
                self.worker._build_verify_draft_probs(self.rows, self.draft_tokens)


class TestCompactVerifyDraftProbs(CustomTestCase):
    """The compact-q path keeps [bs, steps, V_draft] and reads it via the map."""

    def make_worker(self, hot_token_id, target_vocab_size):
        worker = object.__new__(EagleDraftWorker)
        worker.hot_token_id = hot_token_id
        worker.target_worker = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=target_vocab_size)
        )
        worker._init_draft_probs_vocab_scatter()
        return worker

    def setUp(self):
        self.hot = torch.tensor([1, 3, 4, 9, 15], dtype=torch.int64)
        self.vocab = 16
        self.worker = self.make_worker(self.hot, self.vocab)

    def test_target_to_draft_vocab_map_contents(self):
        vocab_map = self.worker.target_to_draft_vocab_map
        self.assertEqual(vocab_map.dtype, torch.int32)
        self.assertEqual(tuple(vocab_map.shape), (self.vocab,))
        self.assertTrue(vocab_map.is_contiguous())
        self.assertEqual(vocab_map[self.hot].tolist(), [0, 1, 2, 3, 4])
        cold = torch.ones(self.vocab, dtype=torch.bool)
        cold[self.hot] = False
        self.assertEqual(vocab_map[cold].tolist(), [-1] * int(cold.sum()))

    def test_compact_path_keeps_draft_width_and_returns_fp32(self):
        tokens = self.hot[torch.tensor([[0, 2, 4], [1, 3, 0]])]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            rows = [torch.rand(2, 5, dtype=dtype) for _ in range(3)]
            out, vocab_map = self.worker._build_verify_draft_probs_and_map(
                rows, tokens, allow_compact_vocab=True
            )
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(tuple(out.shape), (2, 3, 5))
            torch.testing.assert_close(out, torch.stack(rows, dim=1).float())
            self.assertIs(vocab_map, self.worker.target_to_draft_vocab_map)

    def test_default_path_still_scatters_to_target_width(self):
        rows = [torch.rand(2, 5) for _ in range(3)]
        tokens = self.hot[torch.tensor([[0, 2, 4], [1, 3, 0]])]
        out, vocab_map = self.worker._build_verify_draft_probs_and_map(rows, tokens)
        self.assertEqual(tuple(out.shape), (2, 3, self.vocab))
        self.assertIsNone(vocab_map)

    def test_full_width_non_identity_map_is_carried_explicitly(self):
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
            EAGLEDraftCudaGraphRunner,
        )

        perm = torch.tensor([1, 0, 2, 3], dtype=torch.int64)
        worker = self.make_worker(perm, 4)
        rows = [torch.rand(2, 4) for _ in range(3)]
        tokens = perm[torch.tensor([[0, 1, 2], [1, 2, 3]])]
        out, vocab_map = worker._build_verify_draft_probs_and_map(
            rows, tokens, allow_compact_vocab=True
        )
        self.assertEqual(tuple(out.shape), (2, 3, 4))
        torch.testing.assert_close(out, torch.stack(rows, dim=1).float())
        self.assertIs(vocab_map, worker.target_to_draft_vocab_map)
        self.assertEqual(vocab_map.tolist(), [1, 0, 2, 3])

        # CUDA-graph postprocessing slices batch tensors to raw_bs but keeps the
        # [V_target] vocab map intact.
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        sliced = runner._postprocess_output_to_raw_bs(
            (
                torch.zeros(4, 2),
                torch.zeros(4, 2),
                torch.zeros(4, 3, dtype=torch.int64),
                torch.zeros(4, 3, 4),
                vocab_map,
            ),
            raw_bs=2,
        )
        self.assertEqual(tuple(sliced[3].shape), (2, 3, 4))
        self.assertIs(sliced[4], vocab_map)

    def test_compact_async_assert_passes_on_valid_and_filler_rows(self):
        rows = [torch.full((2, 5), (i + 1) / 5, dtype=torch.float32) for i in range(3)]
        tokens = self.hot[torch.tensor([[0, 2, 4], [1, 3, 0]])]
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            out, vocab_map = self.worker._build_verify_draft_probs_and_map(
                rows, tokens, allow_compact_vocab=True
            )
        self.assertEqual(tuple(out.shape), (2, 3, 5))
        self.assertIs(vocab_map, self.worker.target_to_draft_vocab_map)
        # A zeroed (filler) row has no mass anywhere: the probe must not fire.
        rows[0][1] = 0
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            self.worker._build_verify_draft_probs_and_map(
                rows, tokens, allow_compact_vocab=True
            )

    def test_compact_async_assert_fires_on_cold_proposed_token(self):
        rows = [torch.full((2, 5), (i + 1) / 5, dtype=torch.float32) for i in range(3)]
        tokens = self.hot[torch.tensor([[0, 2, 4], [1, 3, 0]])]
        # Target id 2 is cold for this map, so its compact column is -1 / q == 0.
        tokens[0, 1] = 2
        with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
            with self.assertRaises(RuntimeError):
                self.worker._build_verify_draft_probs_and_map(
                    rows, tokens, allow_compact_vocab=True
                )


if __name__ == "__main__":
    unittest.main()
