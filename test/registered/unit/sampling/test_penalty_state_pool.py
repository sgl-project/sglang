"""PenaltyStatePool history, index reuse, stop-token bounds, and overlap build invariants."""

import random
import unittest
from array import array
from functools import partial
from types import SimpleNamespace

import torch

from sglang.srt.sampling.penalties import (
    PenaltyRows,
    PenaltyStatePool,
    apply_scaling_penalties,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import build_penalty_rows, make_sampling_req
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

VOCAB_SIZE = 32
DEVICE = "cpu"


def _req(num, output_ids=(), **sampling_params):
    return make_sampling_req(rid=f"r{num}", output_ids=output_ids, **sampling_params)


def _pool():
    return PenaltyStatePool(VOCAB_SIZE, DEVICE)


def _admit(pool, req):
    pool.alloc([req])
    pool.reset_history([req])


def _expected_penalties(reqs, histories):
    additive = torch.zeros(len(reqs), VOCAB_SIZE)
    scaling = torch.ones(len(reqs), VOCAB_SIZE)
    for i, (req, history) in enumerate(zip(reqs, histories)):
        params = req.sampling_params
        counts = torch.bincount(
            torch.tensor(history, dtype=torch.long), minlength=VOCAB_SIZE
        ).float()
        additive[i] -= params.frequency_penalty * counts
        additive[i] -= params.presence_penalty * (counts > 0)
        if len(history) < params.min_new_tokens:
            additive[i, sorted(params.stop_token_ids or ())] = float("-inf")
        scaling[i] = torch.where(counts > 0, params.repetition_penalty, 1.0)
    return additive, scaling


def _stacked(additive, scaling, batch_size):
    if additive is None:
        additive = torch.zeros(batch_size, VOCAB_SIZE)
    if scaling is None:
        scaling = torch.ones(batch_size, VOCAB_SIZE)
    return torch.stack([additive, scaling])


class TestMinNewTokens(CustomTestCase):
    def test_ignores_stop_ids_outside_vocab(self):
        pool = _pool()
        reqs = [
            _req(
                1,
                min_new_tokens=3,
                stop_token_ids=[-1, 0, 5, VOCAB_SIZE - 1, VOCAB_SIZE, VOCAB_SIZE + 7]
                + [2**63],
            ),
            _req(2, stop_token_ids=[VOCAB_SIZE + 1]),
        ]
        for req in reqs:
            _admit(pool, req)

        additive, _ = build_penalty_rows(reqs, pool).logit_penalties()

        blocked = torch.isneginf(additive)
        self.assertEqual(
            blocked[0].nonzero().flatten().tolist(), [0, 5, VOCAB_SIZE - 1]
        )
        self.assertFalse(blocked[1].any())


class TestHistory(CustomTestCase):
    def _step(self, pool, reqs, histories, rng):
        step = build_penalty_rows(reqs, pool)
        torch.testing.assert_close(
            _stacked(*step.logit_penalties(), len(reqs)),
            torch.stack(_expected_penalties(reqs, histories)),
        )
        tokens = [rng.randrange(VOCAB_SIZE) for _ in reqs]
        step.commit(torch.tensor(tokens))
        for req, token in zip(reqs, tokens):
            req.output_ids.append(token)

    def test_history_follows_join_leave_and_retract(self):
        rng = random.Random(0)
        pool = _pool()
        a = _req(1, frequency_penalty=0.5, presence_penalty=0.25)
        b = _req(2)
        c = _req(3, repetition_penalty=1.5, min_new_tokens=3, stop_token_ids=[7, 9])
        d = _req(4, frequency_penalty=-0.3, repetition_penalty=0.8)

        running = [a, b]
        for req in running:
            _admit(pool, req)
        for _ in range(3):
            self._step(pool, running, [r.output_ids for r in running], rng)

        _admit(pool, c)
        running.append(c)
        for _ in range(4):
            self._step(pool, running, [r.output_ids for r in running], rng)

        # a is retracted (keeps its index).
        running.remove(a)
        _admit(pool, d)
        running.append(d)
        for _ in range(2):
            self._step(pool, running, [r.output_ids for r in running], rng)

        _admit(pool, a)
        running.append(a)
        for _ in range(3):
            self._step(pool, running, [r.output_ids for r in running], rng)

        pool.free(c)
        running.remove(c)
        self._step(pool, running, [r.output_ids for r in running], rng)
        self.assertEqual(pool.num_indices - len(pool.free_indices), 2)

    def test_commit_skips_ids_outside_the_vocab(self):
        pool = _pool()
        reqs = [_req(1, frequency_penalty=1.0), _req(2)]
        for req in reqs:
            _admit(pool, req)

        build_penalty_rows(reqs, pool).commit(torch.tensor([-1, VOCAB_SIZE]))
        build_penalty_rows(reqs, pool).commit(
            torch.tensor([[3, VOCAB_SIZE, -1, 4], [VOCAB_SIZE + 5, 2, 2, 2]]),
            accept_mask=torch.tensor(
                [[True, True, True, False], [False, True, True, False]]
            ),
        )

        additive, _ = build_penalty_rows(reqs[:1], pool).logit_penalties()
        expected, _ = _expected_penalties(reqs[:1], [[3]])
        torch.testing.assert_close(additive, expected)
        self.assertEqual(pool.live_tables().lens[reqs[0].penalty_index].item(), 1)

    def test_commit_into_freed_index_is_reset_by_next_admission(self):
        pool = _pool()
        live = _req(3, frequency_penalty=1.0)
        a = _req(1, frequency_penalty=1.0)
        _admit(pool, live)
        _admit(pool, a)
        index = a.penalty_index
        step = build_penalty_rows([a], pool)

        pool.free(a)
        step.commit(torch.tensor([7]))
        b = _req(2, frequency_penalty=1.0, output_ids=[3])
        _admit(pool, b)
        self.assertEqual(b.penalty_index, index)

        additive, _ = build_penalty_rows([b], pool).logit_penalties()
        torch.testing.assert_close(additive, _expected_penalties([b], [[3]])[0])

    def test_step_after_the_last_free_reads_and_counts_nothing(self):
        pool = _pool()
        a = _req(
            1,
            output_ids=[4, 4],
            frequency_penalty=1.0,
            presence_penalty=0.5,
            repetition_penalty=1.5,
            min_new_tokens=3,
            stop_token_ids=[7],
        )
        b = _req(2, output_ids=[5], presence_penalty=1.0)
        _admit(pool, a)
        _admit(pool, b)
        read_at_launch = build_penalty_rows([a, b], pool)
        tables = read_at_launch.logit_penalties()
        step = build_penalty_rows([a, b], pool)

        pool.free(a)
        pool.free(b)
        self.assertEqual(pool.tables.counts.shape[0], 0)
        # Tables built at launch stay; a first read after the drop applies no penalty.
        self.assertIs(read_at_launch.logit_penalties(), tables)
        self.assertEqual(step.logit_penalties(), (None, None))
        step.commit(torch.tensor([1, 2]))
        self.assertEqual(pool.tables.counts.shape[0], 0)

        c = _req(3, frequency_penalty=1.0, output_ids=[3])
        _admit(pool, c)
        self.assertEqual(c.penalty_index, 0)
        additive, _ = build_penalty_rows([c], pool).logit_penalties()
        torch.testing.assert_close(additive, _expected_penalties([c], [[3]])[0])

    def test_readmission_resets_a_discarded_chunk_sample(self):
        pool = _pool()
        a = _req(1, presence_penalty=1.0)
        _admit(pool, a)
        middle_chunk = build_penalty_rows([a], pool)
        middle_chunk.commit(torch.tensor([9]))

        _admit(pool, a)
        additive, _ = build_penalty_rows([a], pool).logit_penalties()
        torch.testing.assert_close(additive, torch.zeros(1, VOCAB_SIZE))


class TestParams(CustomTestCase):
    def test_reused_index_takes_the_new_request_params(self):
        pool = _pool()
        live = _req(1, presence_penalty=1.0)
        a = _req(2, min_new_tokens=5, stop_token_ids=[3], repetition_penalty=2.0)
        _admit(pool, live)
        _admit(pool, a)
        build_penalty_rows([live, a], pool).logit_penalties()
        index = a.penalty_index

        pool.free(a)
        b = _req(3, frequency_penalty=0.5, output_ids=[3, 3])
        _admit(pool, b)
        self.assertEqual(b.penalty_index, index)

        step = build_penalty_rows([live, b], pool)
        torch.testing.assert_close(
            _stacked(*step.logit_penalties(), 2),
            torch.stack(_expected_penalties([live, b], [[], [3, 3]])),
        )

    def test_wider_stop_set_keeps_earlier_rows(self):
        pool = _pool()
        a = _req(1, min_new_tokens=4, stop_token_ids=[7])
        _admit(pool, a)
        build_penalty_rows([a], pool).logit_penalties()
        b = _req(2, min_new_tokens=4, stop_token_ids=[1, 2, 3, 4, 5])
        c = _req(3, presence_penalty=1.0)
        for req in (b, c):
            _admit(pool, req)

        step = build_penalty_rows([a, b, c], pool)
        torch.testing.assert_close(
            _stacked(*step.logit_penalties(), 3),
            torch.stack(_expected_penalties([a, b, c], [[], [], []])),
        )


class TestFlush(CustomTestCase):
    def test_history_reset_alone_writes_only_its_index(self):
        """A re-admission that queues only a history reset rewrites that index's
        counts and length and leaves the other index and every param alone."""
        pool = _pool()
        a = _req(1, frequency_penalty=0.5, min_new_tokens=3, stop_token_ids=[4, 5])
        b = _req(2, presence_penalty=0.25, output_ids=[7])
        for req in (a, b):
            _admit(pool, req)
        pool.live_tables()

        a.output_ids = array("q", [3, 3, 9])
        pool.reset_history([a])
        tables = pool.live_tables()

        self.assertEqual(tables.lens.tolist(), [3, 1])
        self.assertEqual(tables.counts[0, [3, 7, 9]].tolist(), [2, 0, 1])
        self.assertEqual(tables.counts[1, [3, 7, 9]].tolist(), [0, 1, 0])
        self.assertEqual(tables.frequency.tolist(), [0.5, 0.0])
        self.assertEqual(tables.presence.tolist(), [0.0, 0.25])
        self.assertEqual(tables.min_new_tokens.tolist(), [3, 0])


class TestBuild(CustomTestCase):
    def test_step_built_before_the_previous_sample_reads_it(self):
        """Under overlap a step is built while the previous one is in flight."""
        pool = _pool()
        req = _req(1, frequency_penalty=1.0, output_ids=[2])
        _admit(pool, req)
        previous = build_penalty_rows([req], pool)
        current = build_penalty_rows([req], pool)
        previous.commit(torch.tensor([7]))

        additive, _ = current.logit_penalties()
        expected, _ = _expected_penalties([req], [[2, 7]])
        torch.testing.assert_close(additive, expected)

    def test_overlap_steps_count_each_sample_from_the_first(self):
        """Every penalty sees the in-flight sample, even on a request's first decode step."""
        pool = _pool()
        req = _req(
            1, frequency_penalty=0.5, presence_penalty=0.25, repetition_penalty=1.5
        )
        _admit(pool, req)
        previous = build_penalty_rows([req], pool)
        for history in ([5], [5, 9]):
            current = build_penalty_rows([req], pool)
            previous.commit(torch.tensor(history[-1:]))
            torch.testing.assert_close(
                _stacked(*current.logit_penalties(), 1),
                torch.stack(_expected_penalties([req], [history])),
            )
            previous = current


class TestApply(CustomTestCase):
    def _ref(self, reqs, pool):
        return build_penalty_rows(reqs, pool).logit_penalties()

    def _apply(self, reqs, pool):
        step = build_penalty_rows(reqs, pool)
        logits = torch.randn(len(reqs), VOCAB_SIZE)
        expected = logits.clone()
        additive, scaling = self._ref(reqs, pool)
        if additive is not None:
            expected.add_(additive)
        if scaling is not None:
            apply_scaling_penalties(expected, scaling)
        step.apply(logits)
        self.assertIsNone(step._logit_penalties)
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)

    def test_apply_parity_across_all_penalty_combinations(self):
        for kwargs in (
            dict(frequency_penalty=0.5),
            dict(presence_penalty=0.25),
            dict(repetition_penalty=1.2),
            dict(min_new_tokens=2, stop_token_ids=[2, 3]),
            dict(
                frequency_penalty=0.5,
                presence_penalty=0.25,
                repetition_penalty=1.2,
                min_new_tokens=2,
                stop_token_ids=[2, 3],
            ),
        ):
            reqs = [
                _req(1, output_ids=[2, 3, 2], **kwargs),
                _req(2, output_ids=[7], **kwargs),
            ]
            pool = _pool()
            for req in reqs:
                _admit(pool, req)
            pool.live_tables()
            self._apply(reqs, pool)

    def test_apply_sparse_mixed_batch_matches_buffered_path(self):
        import numpy as np

        reqs = [
            _req(1, frequency_penalty=0.5, output_ids=[2, 3, 2]),
            _req(2, presence_penalty=0.25, output_ids=[7]),
        ]
        pool = _pool()
        for req in reqs:
            _admit(pool, req)
        pool.live_tables()
        host = np.array([0, -1, 1], dtype=np.int64)
        indices = torch.tensor(host, dtype=torch.int32)
        additive, scaling = PenaltyRows.build(pool, indices, host).logit_penalties()
        step = PenaltyRows.build(pool, indices, host)
        logits = torch.randn(3, VOCAB_SIZE)
        expected = logits.clone()
        if additive is not None:
            expected.add_(additive)
        if scaling is not None:
            apply_scaling_penalties(expected, scaling)
        step.apply(logits)
        self.assertIsNone(step._logit_penalties)
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)

    def test_apply_simple_namespace_stub_does_not_crash(self):
        additive = torch.randn(2, VOCAB_SIZE)
        step = SimpleNamespace(logit_penalties=lambda: (additive, None))
        step.apply = partial(PenaltyRows.apply, step)
        logits = torch.zeros(2, VOCAB_SIZE)
        step.apply(logits)
        torch.testing.assert_close(logits, additive)

    def test_apply_min_new_tokens_last_vocab_id_with_padding_has_no_race(self):
        # Request 1 has valid stop token VOCAB_SIZE - 1, while request 2 forces
        # the stop-token table width wider so request 1 is padded with VOCAB_SIZE
        # (which clamps to VOCAB_SIZE - 1). scatter_reduce_(amin) must stay -inf.
        reqs = [
            _req(1, min_new_tokens=3, stop_token_ids=[VOCAB_SIZE - 1]),
            _req(2, min_new_tokens=3, stop_token_ids=[0, 1, 2, 3, 4]),
        ]
        pool = _pool()
        for req in reqs:
            _admit(pool, req)
        pool.live_tables()
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            logits = torch.ones(2, VOCAB_SIZE, dtype=dtype)
            logits[0, VOCAB_SIZE - 1] = float("inf")
            step = build_penalty_rows(reqs, pool)
            step.apply(logits)
            self.assertEqual(logits[0, VOCAB_SIZE - 1].item(), float("-inf"))
            self.assertEqual(logits[0, 0].item(), 1.0)
            self.assertEqual(logits[1, 4].item(), float("-inf"))
            self.assertEqual(logits[1, VOCAB_SIZE - 1].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
