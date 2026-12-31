"""DecodeRows steady-state SamplingBatchInfo caching and per-launch penalty isolation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.custom_logit_processor import DisallowedTokensLogitsProcessor
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import make_sampling_req, publish_sampling_context
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(reqs, slots=None, forward_mode=ForwardMode.DECODE):
    batch = SimpleNamespace(
        reqs=list(reqs),
        forward_mode=forward_mode,
        num_prefill_rows=lambda: 0,
        sampling_info=None,
        decode_rows=None,
    )
    _set_slots(batch, slots or [r.kv.req_pool_idx for r in reqs])
    return batch


def _set_slots(batch, slots):
    batch.req_pool_indices = torch.tensor(slots, dtype=torch.int64)
    batch.req_pool_indices_cpu = batch.req_pool_indices.clone()


class TestDecodeRows(CustomTestCase):
    """A running batch's decode steps share one gather and SamplingBatchInfo
    while its requests and their slots stay the same."""

    def setUp(self):
        super().setUp()
        publish_sampling_context(self, enable_custom_logit_processor=True)
        self.pool = SamplingParamsPool(num_rows=8, vocab_size=8, device="cpu")
        self.reqs = [
            make_sampling_req(slot=1, temperature=0.5),
            make_sampling_req(slot=2, temperature=0.25),
            make_sampling_req(slot=3, temperature=0.75),
        ]
        self.pool.admit(self.reqs)
        p = patch.object(self.pool, "gather", wraps=self.pool.gather)
        p.start()
        self.addCleanup(p.stop)

    def launch(self, batch):
        scheduler = SimpleNamespace(sampling_params_pool=self.pool)
        Scheduler._set_sampling_launch_state(scheduler, batch)
        return batch.sampling_info

    def test_an_unchanged_step_reuses_full_sampling_info_without_gathering(self):
        """Steady decode reuses the full frozen SamplingBatchInfo -- grammars,
        sampling masks, and custom logit processors included."""
        grammar = object()
        rich_reqs = [
            make_sampling_req(slot=1, temperature=0.5, grammar=grammar),
            make_sampling_req(
                slot=2,
                temperature=0.25,
                return_sampling_mask=True,
                sampling_logprobs_mode="support",
            ),
            make_sampling_req(
                slot=3,
                temperature=0.75,
                custom_logit_processor=DisallowedTokensLogitsProcessor.to_str(),
                custom_params={"token_ids": [1]},
            ),
        ]
        self.pool.admit(rich_reqs)
        batch = _batch(rich_reqs)
        first = self.launch(batch)
        decode_rows = batch.decode_rows
        self.pool.gather.reset_mock()

        second = self.launch(batch)

        self.pool.gather.assert_not_called()
        self.assertIs(second, first)
        self.assertIs(batch.decode_rows, decode_rows)
        self.assertEqual(second.grammars, [grammar, None, None])
        self.assertEqual(second.sampling_mask_batch_indices.tolist(), [1])
        self.assertEqual(len(second.custom_logit_processors), 1)
        self.assertEqual(second.custom_logit_processors[0].rows_host, [2])

    def test_each_key_change_gathers_again(self):
        successor = make_sampling_req(slot=2, temperature=0.125)
        cases = {
            "a new request in a reused slot": (
                [self.reqs[0], successor, self.reqs[2]],
                [1, 2, 3],
                [successor],
                [0.5, 0.125, 0.75],
            ),
            "a reordered step": (self.reqs[::-1], [3, 2, 1], [], [0.75, 0.25, 0.5]),
            "a request readmitted into another slot": (
                self.reqs,
                [1, 6, 3],
                [make_sampling_req(slot=6, temperature=0.25)],
                [0.5, 0.25, 0.75],
            ),
        }
        for name, (reqs, slots, writes, temperatures) in cases.items():
            with self.subTest(name):
                self.pool.admit(self.reqs)
                batch = _batch(self.reqs)
                self.launch(batch)
                decode_rows = batch.decode_rows
                if writes:
                    self.pool.admit(writes)
                batch.reqs = list(reqs)
                _set_slots(batch, slots)

                rows = self.launch(batch)

                self.assertEqual(rows.temperatures.view(-1).tolist(), temperatures)
                self.assertIsNot(batch.decode_rows, decode_rows)
                self.assertEqual(batch.decode_rows.slots.tolist(), slots)

    def test_beam_tail_rows_are_outside_the_key(self):
        """Tail rows past the requests' rows take no params: a step with and
        without them shares the rows."""
        batch = _batch(self.reqs)
        first = self.launch(batch)
        _set_slots(batch, [1, 2, 3, 4, 5])

        rows = self.launch(batch)

        self.assertIs(rows, first)
        self.assertEqual(batch.decode_rows.slots.tolist(), [1, 2, 3])

    def test_non_decode_launches_leave_the_decode_rows(self):
        """A decode batch converted to extend for one step gathers its own rows
        and keeps the decode rows for its next decode step."""
        batch = _batch(self.reqs)
        first = self.launch(batch)
        decode_rows = batch.decode_rows
        batch.forward_mode = ForwardMode.EXTEND

        extend = self.launch(batch)
        batch.forward_mode = ForwardMode.DECODE
        rows = self.launch(batch)

        self.assertIsNot(extend.temperatures, first.temperatures)
        self.assertIs(batch.decode_rows, decode_rows)
        self.assertIs(rows, first)

    def test_each_launch_gets_its_own_penalties(self):
        """for_another_launch reuses cached tensors while giving each decode
        launch its own PenaltyRows reflecting newly committed tokens."""
        penalized = make_sampling_req(slot=2, temperature=0.25, frequency_penalty=1.0)
        reqs = [self.reqs[0], penalized, self.reqs[2]]
        self.pool.admit(reqs)
        batch = _batch(reqs)

        first = self.launch(batch)
        first_add, _ = first.penalties.logit_penalties()
        self.assertEqual(first_add[1, 3].item(), 0.0)
        first.penalties.commit(torch.tensor([0, 3, 0]))

        second = self.launch(batch)
        self.assertIsNot(second, first)
        self.assertIs(second.temperatures, first.temperatures)
        self.assertIsNot(second.penalties, first.penalties)
        self.assertIs(second.penalties.penalty_indices, first.penalties.penalty_indices)
        self.assertEqual(second.penalties.rows.tolist(), [1])

        second_add, _ = second.penalties.logit_penalties()
        self.assertEqual(second_add[1, 3].item(), -1.0)
        # First launch keeps its own cached pre-commit penalties.
        self.assertEqual(first.penalties.logit_penalties()[0][1, 3].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
