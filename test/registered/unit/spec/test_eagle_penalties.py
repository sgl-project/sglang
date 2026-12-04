"""CPU-only tests for speculative verify penalties."""

from types import SimpleNamespace

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.draft_penalties import apply_draft_token_penalties
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sampling_info(**kwargs):
    defaults = dict(
        draft_presence_penalties=None,
        draft_frequency_penalties=None,
        draft_repetition_penalties=None,
        draft_cumulated_presence_penalties=None,
        draft_cumulated_repetition_penalties=None,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _committed_state(bs, vocab, committed, presence=None, repetition=None):
    """Penalizer state for the committed tokens (root included), as the orchestrator holds it."""
    base_presence = torch.zeros(bs, vocab)
    base_repetition = torch.ones(bs, vocab)
    for b, toks in enumerate(committed):
        for t in set(toks):
            if presence is not None:
                base_presence[b, t] = presence[b]
            if repetition is not None:
                base_repetition[b, t] = repetition[b]
    return base_presence, base_repetition


def _non_speculative_row(raw, multiset, presence, frequency, repetition):
    """Logits a non-speculative step applies for the given output-token multiset."""
    out = raw.clone()
    for t, n in multiset.items():
        if presence is not None:
            out[t] -= presence
        if frequency is not None:
            out[t] -= frequency * n
    for t in multiset:
        if repetition is not None:
            out[t] = out[t] * repetition if out[t] < 0 else out[t] / repetition
    return out


class TestDraftTokenPenalties(CustomTestCase):
    def test_row_j_adds_drafts_one_through_j(self):
        # Root 1 is committed. Drafts 2, 3, 4, 5. Row j is conditioned on c0..cj.
        candidates = torch.tensor([[1, 2, 3, 4, 5]])
        base_presence, _ = _committed_state(1, 8, [[1]], presence=[1.5])
        logits = torch.zeros(1, 5, 8)
        sampling_info = _sampling_info(
            draft_presence_penalties=torch.tensor([[1.5]]),
            draft_cumulated_presence_penalties=base_presence,
        )

        apply_draft_token_penalties(logits, candidates, sampling_info)

        penalised = [sorted((logits[0, j] < 0).nonzero().flatten().tolist()) for j in range(5)]
        self.assertEqual(penalised, [[], [2], [2, 3], [2, 3, 4], [2, 3, 4, 5]])

    def test_draft_equal_to_root_is_not_penalised_again(self):
        candidates = torch.tensor([[1, 1, 2]])
        base_presence, _ = _committed_state(1, 5, [[1]], presence=[1.5])
        logits = torch.zeros(1, 3, 5)
        sampling_info = _sampling_info(
            draft_presence_penalties=torch.tensor([[1.5]]),
            draft_cumulated_presence_penalties=base_presence,
        )

        apply_draft_token_penalties(logits, candidates, sampling_info)

        self.assertEqual(logits[0, 0].tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(logits[0, 1].tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(logits[0, 2].tolist(), [0, 0, -1.5, 0, 0])

    def test_frequency_counts_draft_occurrences_but_not_the_root(self):
        candidates = torch.tensor([[1, 2, 2]])
        logits = torch.zeros(1, 3, 5)
        sampling_info = _sampling_info(
            draft_frequency_penalties=torch.tensor([[0.5]]),
        )

        apply_draft_token_penalties(logits, candidates, sampling_info)

        self.assertEqual(logits[0, 0].tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(logits[0, 1].tolist(), [0, 0, -0.5, 0, 0])
        self.assertEqual(logits[0, 2].tolist(), [0, 0, -1.0, 0, 0])

    def test_matches_non_speculative_penalties_on_every_row(self):
        """Randomised: every verify row equals a non-speculative step over committed + c1..cj."""
        gen = torch.Generator().manual_seed(0)
        cases = [
            dict(presence=1.5, frequency=None, repetition=None),  # benchmark sampling
            dict(presence=None, frequency=0.7, repetition=None),
            dict(presence=None, frequency=None, repetition=1.3),
            dict(presence=1.5, frequency=0.7, repetition=None),
        ]
        vocab, bs = 12, 4
        for case in cases:
            for draft_token_num in (2, 3, 5, 8):
                for _ in range(50):
                    raw = torch.randn(bs, draft_token_num, vocab, generator=gen)
                    candidates = torch.randint(0, 6, (bs, draft_token_num), generator=gen)
                    committed = []
                    for b in range(bs):
                        n = int(torch.randint(0, 6, (1,), generator=gen))
                        earlier = torch.randint(0, 8, (n,), generator=gen).tolist()
                        committed.append(earlier + [int(candidates[b, 0])])  # root is committed
                    pres = [case["presence"]] * bs if case["presence"] else None
                    rep = [case["repetition"]] * bs if case["repetition"] else None
                    base_presence, base_repetition = _committed_state(bs, vocab, committed, pres, rep)

                    # Logits after the committed-context penalties, as eagle_sample has them.
                    logits = torch.empty_like(raw)
                    for b in range(bs):
                        ms = {}
                        for t in committed[b]:
                            ms[t] = ms.get(t, 0) + 1
                        for j in range(draft_token_num):
                            logits[b, j] = _non_speculative_row(raw[b, j], ms, case["presence"], case["frequency"], case["repetition"])

                    sampling_info = _sampling_info(
                        draft_presence_penalties=torch.tensor([[case["presence"]]] * bs) if case["presence"] else None,
                        draft_frequency_penalties=torch.tensor([[case["frequency"]]] * bs) if case["frequency"] else None,
                        draft_repetition_penalties=torch.tensor([[case["repetition"]]] * bs) if case["repetition"] else None,
                        draft_cumulated_presence_penalties=base_presence if case["presence"] else None,
                        draft_cumulated_repetition_penalties=base_repetition if case["repetition"] else None,
                    )
                    apply_draft_token_penalties(logits.view(bs * draft_token_num, vocab), candidates, sampling_info)

                    for b in range(bs):
                        for j in range(draft_token_num):
                            ms = {}
                            for t in committed[b] + candidates[b, 1 : j + 1].tolist():
                                ms[t] = ms.get(t, 0) + 1
                            expected = _non_speculative_row(raw[b, j], ms, case["presence"], case["frequency"], case["repetition"])
                            torch.testing.assert_close(logits[b, j], expected, msg=f"{case} D={draft_token_num} b={b} row={j}")


class TestPenaltyCumulation(CustomTestCase):
    def test_spec_step_cumulates_all_accepted_tokens(self):
        calls = []

        class FakeOrchestrator:
            def cumulate_output_tokens(self, output_ids, row_indices=None):
                calls.append((output_ids.tolist(), row_indices.tolist()))

        batch = object.__new__(ScheduleBatch)
        batch.device = "cpu"
        batch.reqs = [
            SimpleNamespace(
                output_ids=[10, 11],
                origin_input_ids=[1, 2, 3],
                penalty_cumulated_output_len=None,
            ),
            SimpleNamespace(
                output_ids=[],
                origin_input_ids=[4, 5],
                penalty_cumulated_output_len=None,
            ),
        ]
        batch.sampling_info = SimpleNamespace(penalizer_orchestrator=FakeOrchestrator())

        batch.cumulate_penalty_output_tokens()

        self.assertEqual(calls, [([10, 5], [0, 1]), ([11], [0])])

    def test_later_step_only_cumulates_new_tokens(self):
        calls = []

        class FakeOrchestrator:
            def cumulate_output_tokens(self, output_ids, row_indices=None):
                calls.append((output_ids.tolist(), row_indices.tolist()))

        batch = object.__new__(ScheduleBatch)
        batch.device = "cpu"
        batch.reqs = [
            SimpleNamespace(
                output_ids=[10, 11, 12],
                origin_input_ids=[1, 2, 3],
                penalty_cumulated_output_len=2,
            ),
            SimpleNamespace(
                output_ids=[7],
                origin_input_ids=[4, 5],
                penalty_cumulated_output_len=0,
            ),
        ]
        batch.sampling_info = SimpleNamespace(penalizer_orchestrator=FakeOrchestrator())

        batch.cumulate_penalty_output_tokens()

        self.assertEqual(calls, [([12, 7], [0, 1])])

    def test_external_cumulation_skips_stale_output_ids(self):
        calls = []

        class FakeOrchestrator:
            def cumulate_output_tokens(self, output_ids, row_indices=None):
                calls.append((output_ids.tolist(), row_indices.tolist()))

        batch = object.__new__(ScheduleBatch)
        batch.device = "cpu"
        batch.reqs = [
            SimpleNamespace(
                output_ids=[10, 11],
                origin_input_ids=[1, 2, 3],
                penalty_cumulated_output_len=0,
                penalty_external_cumulation=True,
            )
        ]
        batch.sampling_info = SimpleNamespace(penalizer_orchestrator=FakeOrchestrator())

        batch.cumulate_penalty_output_tokens()

        self.assertEqual(calls, [])


class TestAcceptedTokenCumulation(CustomTestCase):
    def test_accept_lens_mask_each_verify_position(self):
        calls = []

        class FakeOrchestrator:
            is_required = True

            def cumulate_output_tokens_masked(self, output_ids, mask):
                calls.append((output_ids.tolist(), mask.tolist()))

        sampling_info = object.__new__(SamplingBatchInfo)
        sampling_info.penalizer_orchestrator = FakeOrchestrator()

        sampling_info.cumulate_accepted_output_tokens(
            torch.tensor([[10, 11, 12], [20, 21, 22]]),
            torch.tensor([2, 1]),
        )

        self.assertEqual(
            calls,
            [
                ([10, 20], [True, True]),
                ([11, 21], [True, False]),
                ([12, 22], [False, False]),
            ],
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
