import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

POOL = "sglang.srt.sampling.sampling_params_pool"
INFO = "sglang.srt.sampling.sampling_batch_info"


def _req(slot, temperature=1.0, penalty_index=None):
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        sampling_params=SimpleNamespace(
            temperature=temperature,
            top_p=1.0,
            top_k=TOP_K_ALL,
            min_p=0.0,
            sampling_seed=None,
            watermark=None,
            custom_params=None,
        ),
        filler_seed=0,
        penalty_index=penalty_index,
        logit_bias_entries=None,
        grammar=None,
        custom_logit_processor=None,
        return_sampling_mask=False,
        sampling_logprobs_mode=None,
    )


def _batch(reqs, slots=None, forward_mode=ForwardMode.DECODE):
    batch = SimpleNamespace(
        reqs=list(reqs),
        forward_mode=forward_mode,
        num_prefill_rows=lambda: 0,
        device="cpu",
        model_config=SimpleNamespace(vocab_size=8),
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
        exec_ns = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            features=SimpleNamespace(
                watermark_algorithm=None,
                enable_custom_logit_processor=False,
            ),
        )
        for target, value in (
            (f"{POOL}.get_exec", exec_ns),
            (f"{INFO}.get_exec", exec_ns),
            (f"{POOL}.get_spec", SimpleNamespace(speculative_algorithm=None)),
            (f"{POOL}.num_watermark_fields", 0),
        ):
            p = patch(target, lambda value=value: value)
            p.start()
            self.addCleanup(p.stop)
        self.pool = SamplingParamsPool(num_rows=8, vocab_size=8, device="cpu")
        self.reqs = [_req(1, 0.5), _req(2, 0.25), _req(3, 0.75)]
        self.pool.write(self.reqs)
        p = patch.object(self.pool, "gather", wraps=self.pool.gather)
        p.start()
        self.addCleanup(p.stop)

    def launch(self, batch):
        scheduler = SimpleNamespace(
            sampling_params_pool=self.pool,
            model_config=SimpleNamespace(vocab_size=8),
        )
        Scheduler._set_sampling_launch_state(scheduler, batch)
        return batch.sampling_info

    def test_an_unchanged_step_gathers_nothing(self):
        batch = _batch(self.reqs)
        first = self.launch(batch)
        decode_rows = batch.decode_rows
        self.pool.gather.reset_mock()

        second = self.launch(batch)

        self.pool.gather.assert_not_called()
        self.assertIs(second, first)
        self.assertIs(second.temperatures, first.temperatures)
        self.assertIs(batch.decode_rows, decode_rows)

    def test_each_key_change_gathers_again(self):
        successor = _req(2, 0.125)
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
                [_req(6, 0.25)],
                [0.5, 0.25, 0.75],
            ),
        }
        for name, (reqs, slots, writes, temperatures) in cases.items():
            with self.subTest(name):
                self.pool.write(self.reqs)
                batch = _batch(self.reqs)
                self.launch(batch)
                decode_rows = batch.decode_rows
                self.pool.write(writes)
                batch.reqs = list(reqs)
                _set_slots(batch, slots)

                rows = self.launch(batch)

                self.assertEqual(rows.temperatures.view(-1).tolist(), temperatures)
                self.assertIsNot(batch.decode_rows, decode_rows)
                self.assertEqual(batch.decode_rows.slots, slots)

    def test_beam_tail_rows_are_outside_the_key(self):
        """Tail rows past the requests' rows take no params: a step with and
        without them shares the rows."""
        batch = _batch(self.reqs)
        first = self.launch(batch)
        _set_slots(batch, [1, 2, 3, 4, 5])

        rows = self.launch(batch)

        self.assertIs(rows.temperatures, first.temperatures)
        self.assertEqual(batch.decode_rows.slots, [1, 2, 3])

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
        self.assertIs(rows.temperatures, first.temperatures)

    def test_each_launch_gets_its_own_penalties(self):
        """PenaltyRows caches its launch's penalties from the counts then."""
        self.pool.penalty_state_pool = SimpleNamespace(kinds=[1])
        self.reqs[1].penalty_index = 0
        self.pool.write([self.reqs[1]])
        batch = _batch(self.reqs)

        first = self.launch(batch).penalties
        first._logit_penalties = (None, None)
        second = self.launch(batch).penalties

        self.assertIsNot(second, first)
        self.assertIsNone(second._logit_penalties)
        self.assertIs(second.penalty_indices, first.penalty_indices)
        self.assertEqual(second.rows.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
