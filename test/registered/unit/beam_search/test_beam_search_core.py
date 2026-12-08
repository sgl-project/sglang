"""Golden and differential tests for the beam search core.

Covers the pure selection functions (joint_select / select_final_topk), the
backpointer history DAG, and the BeamGroup lifecycle. The differential oracle is
a naive walk-in-order loop written here, not the implementation under test.
"""

import gc
import random
import unittest
import weakref
from types import SimpleNamespace

import torch

from sglang.srt.beam_search import (
    BeamGroup,
    BeamNode,
    joint_select,
    materialize_tokens,
    select_final_topk,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def T(data, dtype):
    return torch.tensor(data, dtype=dtype)


def run_select(cum, logprobs, tokens, stop_ids, k):
    return joint_select(
        T(cum, torch.float32),
        T(logprobs, torch.float32),
        T(tokens, torch.int64),
        T(sorted(stop_ids), torch.int64),
        k,
    )


def reference_select(cum, logprobs, tokens, stop_ids, k):
    """Naive port of the original walk-in-order expansion loop."""
    num_candidates = len(logprobs[0])
    cands = [
        (cum[r] + logprobs[r][c], r, tokens[r][c])
        for r in range(len(cum))
        for c in range(num_candidates)
    ]
    cands.sort(key=lambda x: -x[0])
    cands = cands[:num_candidates]

    survivors, finished = [], []
    for score, row, token in cands:
        if token in stop_ids:
            finished.append((score, row, token))
        else:
            survivors.append((score, row, token))
            if len(survivors) == k:
                break
    return survivors, finished


def unpack(sel):
    ns, nf = int(sel.num_survivors), int(sel.num_finished)
    survivors = list(
        zip(
            sel.new_cum_logprobs[:ns].tolist(),
            sel.parent_idx[:ns].tolist(),
            sel.next_tokens[:ns].tolist(),
        )
    )
    finished = list(
        zip(
            sel.fin_cum_logprobs[:nf].tolist(),
            sel.fin_parent_idx[:nf].tolist(),
            sel.fin_tokens[:nf].tolist(),
        )
    )
    return survivors, finished


class TestBeamLogitsCapture(CustomTestCase):
    def test_deferred_decode_captures_full_vocab_before_splitting_rows(self):
        """Beam selection must retain peer-vocab logits before leader sampling."""
        import dataclasses

        from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        full = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        shard = full[:, :4]

        class Processor:
            def finish_deferred_gather(self, local):
                # Capture must gather all rows before separating the beam tail.
                assert local.shape == (4, 4)
                return torch.cat((local, full[:, 4:]), dim=-1)

        cached = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_logits_shard=shard,
            next_token_logits_deferred_processor=Processor(),
        )
        output = dataclasses.replace(cached)
        batch = SimpleNamespace(
            beam_tail=SimpleNamespace(
                num_base_rows=2, entries=[SimpleNamespace(leader_idx=1)]
            )
        )
        forward_batch = SimpleNamespace(positions=torch.arange(4))
        capture_pre_sample_logits(batch, forward_batch, output)

        torch.testing.assert_close(output.next_token_logits, full[:2])
        torch.testing.assert_close(output.beam.leader_logits, full[1:2])
        torch.testing.assert_close(output.beam.tail_logits, full[2:])
        self.assertIsNone(output.next_token_logits_deferred_processor)
        self.assertIsNotNone(cached.next_token_logits_deferred_processor)
        # In-place sampling must spare both the captured leader and member rows.
        output.next_token_logits.zero_()
        torch.testing.assert_close(output.beam.leader_logits, full[1:2])
        torch.testing.assert_close(output.beam.tail_logits, full[2:])


class TestJointSelectGolden(CustomTestCase):
    CUM = [0.0, -1.0]
    LOGPROBS = [[-0.1, -0.2, -0.3, -0.4], [-0.05, -0.5, -0.6, -0.7]]
    TOKENS = [[10, 11, 12, 13], [20, 21, 22, 23]]

    def assert_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (a_score, a_row, a_tok), (e_score, e_row, e_tok) in zip(actual, expected):
            self.assertAlmostEqual(a_score, e_score, places=5)
            self.assertEqual((a_row, a_tok), (e_row, e_tok))

    def test_stop_routing(self):
        # Sorted walk: 10 survives, 11 is a stop (examined), 12 survives -> stop.
        # 13 and every row-1 candidate fall outside the examined window.
        sel = run_select(self.CUM, self.LOGPROBS, self.TOKENS, {11, 20}, 2)
        survivors, finished = unpack(sel)
        self.assert_close(survivors, [(-0.1, 0, 10), (-0.3, 0, 12)])
        self.assert_close(finished, [(-0.2, 0, 11)])

    def test_insufficient_survivors(self):
        sel = run_select(
            [0.0], [[-0.1, -0.2, -0.3, -0.4]], [[5, 6, 7, 8]], {5, 6, 7}, 2
        )
        survivors, finished = unpack(sel)
        self.assert_close(survivors, [(-0.4, 0, 8)])
        self.assert_close(finished, [(-0.1, 0, 5), (-0.2, 0, 6), (-0.3, 0, 7)])

    def test_select_final_topk(self):
        sel = select_final_topk(
            T(self.CUM, torch.float32),
            T(self.LOGPROBS, torch.float32),
            T(self.TOKENS, torch.int64),
            2,
        )
        self.assertEqual(sel.tokens.tolist(), [10, 11])
        self.assertEqual(sel.parent_idx.tolist(), [0, 0])
        for actual, expected in zip(sel.cum_logprobs.tolist(), [-0.1, -0.2]):
            self.assertAlmostEqual(actual, expected, places=5)


class TestJointSelectDifferential(CustomTestCase):
    def test_random_vs_reference(self):
        rng = random.Random(42)
        torch.manual_seed(42)
        for trial in range(200):
            k = rng.choice([1, 2, 3, 5])
            num_rows = rng.choice([1, k])
            num_candidates = 2 * k
            vocab = list(range(100))

            logprobs = torch.randn(num_rows, num_candidates)
            tokens = [rng.sample(vocab, num_candidates) for _ in range(num_rows)]
            cum = [rng.uniform(-5, 0) for _ in range(num_rows)]
            stop_density = rng.choice([0.0, 0.3, 0.9, 1.0])
            stop_ids = {t for t in vocab if rng.random() < stop_density}

            sel = joint_select(
                T(cum, torch.float32),
                logprobs,
                T(tokens, torch.int64),
                T(sorted(stop_ids), torch.int64),
                k,
            )
            survivors, finished = unpack(sel)
            ref_survivors, ref_finished = reference_select(
                cum, logprobs.tolist(), tokens, stop_ids, k
            )

            msg = f"trial={trial} k={k} rows={num_rows} density={stop_density}"
            self.assertEqual(len(survivors), len(ref_survivors), msg)
            self.assertEqual(len(finished), len(ref_finished), msg)
            for actual, expected in zip(
                survivors + finished, ref_survivors + ref_finished
            ):
                self.assertAlmostEqual(actual[0], expected[0], places=4, msg=msg)
                self.assertEqual(actual[1:], expected[1:], msg)


class TestHistory(CustomTestCase):
    def test_materialize(self):
        a = BeamNode(1)
        b = BeamNode(2, a)
        c = BeamNode(3, a)  # reparent: sibling branch off the same prefix
        self.assertEqual(materialize_tokens(b), [1, 2])
        self.assertEqual(materialize_tokens(c), [1, 3])
        self.assertEqual(materialize_tokens(None), [])


class TestBeamGroup(CustomTestCase):
    def _make_group(self, **kwargs):
        defaults = dict(beam_width=2, stop_token_ids=[99], max_new_tokens=3)
        defaults.update(kwargs)
        return BeamGroup(**defaults)

    def test_lifecycle_eos_and_length_finish(self):
        group = self._make_group()

        # Prefill selection: single pseudo-row frontier.
        sel = run_select([0.0], [[-0.1, -0.2, -0.3, -0.4]], [[1, 2, 3, 4]], {99}, 2)
        self.assertFalse(group.advance(sel))
        self.assertEqual(
            [materialize_tokens(leaf) for leaf in group.leaves], [[1], [2]]
        )

        # The best candidate is a stop token; two survivors remain.
        sel = run_select(
            [-0.1, -0.2],
            [[-0.05, -0.2, -0.5, -0.9], [-0.11, -0.4, -0.8, -1.2]],
            [[99, 5, 6, 7], [8, 9, 10, 11]],
            {99},
            2,
        )
        self.assertFalse(group.advance(sel))
        self.assertEqual(len(group.completed), 1)
        self.assertEqual(
            [materialize_tokens(leaf) for leaf in group.leaves], [[1, 5], [2, 8]]
        )

        # max_new_tokens reached: host decides, final top-k all finish.
        self.assertTrue(group.next_step_is_final())
        fsel = select_final_topk(
            group.frontier_cum_logprobs,
            T([[-0.1, -0.9], [-0.05, -0.9]], torch.float32),
            T([[12, 13], [14, 15]], torch.int64),
            2,
        )
        group.advance_final_frontier(fsel)
        self.assertTrue(group.launch_complete())
        self.assertTrue(group.commit_pending())

        results = group.finalize()
        self.assertEqual(len(results), 2)
        # EOS beam: cum -0.15 over 2 tokens -> score -0.075, the best.
        self.assertEqual(results[0].tokens, [1, 99])
        self.assertEqual(results[0].matched_token, 99)
        self.assertAlmostEqual(results[0].beam_score, -0.075, places=5)
        # Runner-up: [2, 8, 14] with cum -0.36 over 3 tokens -> -0.12.
        self.assertEqual(results[1].tokens, [2, 8, 14])
        self.assertIsNone(results[1].matched_token)
        self.assertAlmostEqual(results[1].beam_score, -0.12, places=5)

    def test_insufficient_survivors_finishes_group(self):
        group = self._make_group(stop_token_ids=[5, 6, 7])
        sel = run_select(
            [0.0], [[-0.1, -0.2, -0.3, -0.4]], [[5, 6, 7, 8]], {5, 6, 7}, 2
        )
        self.assertTrue(group.advance(sel))
        results = group.finalize()
        # Pool: three stop-finished beams + the folded-in partial survivor.
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].tokens, [5])
        self.assertAlmostEqual(results[0].beam_score, -0.1, places=5)

    def test_out_of_vocab_stop_ids_are_dropped(self):
        """Out-of-vocab stop ids never match and must not break the group's tensor."""
        from sglang.srt.beam_search.coordinator import BeamCoordinator

        req = SimpleNamespace(eos_token_ids={2}, tokenizer=None)
        params = SimpleNamespace(
            ignore_eos=False, stop_token_ids={-1, 0, 5, 31, 32, 2**63}
        )
        ids = BeamCoordinator._collect_stop_token_ids(req, params, vocab_size=32)
        self.assertEqual(ids, [0, 2, 5, 31])
        group = self._make_group(stop_token_ids=ids)
        self.assertEqual(group.stop_token_ids.tolist(), ids)

    def test_dropped_request_frees_its_group_without_a_gc_pass(self):
        """Dropping the request frees its group by refcount: a cycle between them
        would leave finished requests to full GC passes."""

        class Req:  # weakly referenceable, as the scheduler's Req is
            pass

        req = Req()
        req.beam_group = self._make_group()
        req.beam_group.leader = req
        self.assertIs(req.beam_group.leader, req)
        group = weakref.ref(req.beam_group)
        gc.disable()
        try:
            del req
            self.assertIsNone(group())
        finally:
            gc.enable()


if __name__ == "__main__":
    unittest.main()
