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
        ),
        filler_seed=0,
        penalty_index=penalty_index,
    )


class _SamplingInfo:
    def set_step_state(self, reqs, rows):
        self.rows = rows


def _batch(reqs, slots=None, forward_mode=ForwardMode.DECODE):
    if slots is None:
        slots = [r.kv.req_pool_idx for r in reqs]
    indices = torch.tensor(slots, dtype=torch.int64)
    return SimpleNamespace(
        reqs=list(reqs),
        req_pool_indices=indices,
        req_pool_indices_cpu=indices.clone(),
        forward_mode=forward_mode,
        sampling_info=_SamplingInfo(),
    )


class TestDecodeRows(CustomTestCase):
    """The scheduler's decode steps share one gather while their requests and
    slots stay the same, per PP microbatch."""

    def setUp(self):
        super().setUp()
        exec_ns = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            features=SimpleNamespace(watermark_algorithm=None),
        )
        for target, value in (
            (f"{POOL}.get_exec", exec_ns),
            (f"{POOL}.get_spec", SimpleNamespace(speculative_algorithm=None)),
            (f"{POOL}.num_watermark_fields", 0),
        ):
            p = patch(target, lambda value=value: value)
            p.start()
            self.addCleanup(p.stop)
        self.pool = SamplingParamsPool(num_rows=8, vocab_size=8, device="cpu")
        self.reqs = [_req(1, 0.5), _req(2, 0.25), _req(3, 0.75)]
        self.pool.write(self.reqs)
        self.scheduler = SimpleNamespace(sampling_params_pool=self.pool, decode_rows={})
        self.index_selects = 0
        index_select = torch.Tensor.index_select

        def counted(tensor, *args, **kwargs):
            self.index_selects += 1
            return index_select(tensor, *args, **kwargs)

        p = patch.object(torch.Tensor, "index_select", counted)
        p.start()
        self.addCleanup(p.stop)

    def launch(self, batch, mb_id=0):
        Scheduler._set_sampling_step_state(self.scheduler, batch, mb_id)
        return batch.sampling_info.rows

    def assert_temperatures(self, rows, expected):
        self.assertEqual(rows.temperatures.view(-1).tolist(), expected)

    def test_an_unchanged_step_launches_no_index_select(self):
        first = self.launch(_batch(self.reqs))
        self.index_selects = 0

        rows = self.launch(_batch(self.reqs))

        self.assertEqual(self.index_selects, 0)
        self.assertIs(rows.temperatures, first.temperatures)

    def test_a_changed_request_set_gathers_again(self):
        self.launch(_batch(self.reqs))

        rows = self.launch(_batch(self.reqs[:2]))

        self.assert_temperatures(rows, [0.5, 0.25])

    def test_a_new_request_in_a_reused_slot_gathers_again(self):
        self.launch(_batch(self.reqs))
        successor = _req(2, 0.125)
        self.pool.write([successor])

        rows = self.launch(_batch([self.reqs[0], successor, self.reqs[2]]))

        self.assert_temperatures(rows, [0.5, 0.125, 0.75])

    def test_a_reordered_step_gathers_again(self):
        self.launch(_batch(self.reqs))

        rows = self.launch(_batch(self.reqs[::-1]))

        self.assert_temperatures(rows, [0.75, 0.25, 0.5])

    def test_a_request_in_another_slot_gathers_again(self):
        self.launch(_batch(self.reqs))
        moved = self.reqs[1]
        moved.kv.req_pool_idx = 6
        self.pool.write([moved])
        self.index_selects = 0

        self.launch(_batch(self.reqs))

        self.assertEqual(self.index_selects, 1)
        self.assertEqual(self.scheduler.decode_rows[0].slots, [1, 6, 3])

    def test_beam_tail_rows_are_outside_the_key(self):
        """Tail rows past the requests' rows take no params: a step with and
        without them shares the rows."""
        first = self.launch(_batch(self.reqs))

        rows = self.launch(_batch(self.reqs, slots=[1, 2, 3, 4, 5]))

        self.assertIs(rows.temperatures, first.temperatures)
        self.assertEqual(self.scheduler.decode_rows[0].slots, [1, 2, 3])

    def test_each_pp_microbatch_keeps_its_own_rows(self):
        first = self.launch(_batch(self.reqs[:1]), mb_id=0)
        second = self.launch(_batch(self.reqs[1:]), mb_id=1)
        self.index_selects = 0

        rows = self.launch(_batch(self.reqs[:1]), mb_id=0)
        other = self.launch(_batch(self.reqs[1:]), mb_id=1)

        self.assertEqual(self.index_selects, 0)
        self.assertIs(rows.temperatures, first.temperatures)
        self.assertIs(other.temperatures, second.temperatures)

    def test_non_decode_launches_keep_the_decode_rows(self):
        """A DP attention idle step or an extend step in between does not
        evict the decode step's rows."""
        first = self.launch(_batch(self.reqs))
        self.launch(_batch([], forward_mode=ForwardMode.IDLE))
        self.launch(_batch(self.reqs[:1], forward_mode=ForwardMode.EXTEND))
        self.index_selects = 0

        rows = self.launch(_batch(self.reqs))

        self.assertEqual(self.index_selects, 0)
        self.assertIs(rows.temperatures, first.temperatures)

    def test_each_launch_gets_its_own_step_penalties(self):
        """StepPenalties caches its launch's penalties from the counts then."""
        self.pool.penalty_status_pool = SimpleNamespace(kinds=[1])
        self.reqs[1].penalty_index = 0
        self.pool.write([self.reqs[1]])

        first = self.launch(_batch(self.reqs)).step_penalties
        first._logit_penalties = (None, None)
        second = self.launch(_batch(self.reqs)).step_penalties

        self.assertIsNot(second, first)
        self.assertIsNone(second._logit_penalties)
        self.assertIs(second.penalty_indices, first.penalty_indices)
        self.assertEqual(second.batch_indices.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
