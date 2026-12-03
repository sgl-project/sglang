"""Runtime updates of the scheduling knobs through /set_internal_state:
``chunked_prefill_size`` (lowered below its launch value, scheduler only),
``prefill_decode_interval`` and ``prefill_decode_interval_min_bs``.

The scheduler is a stand-in holding the attributes the controller reads.

Run:  python -m pytest test/registered/unit/managers/test_internal_state_scheduling.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler_components import internal_state
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.runtime_context import get_schedule, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAUNCH_CHUNK = 8192


class TestSchedulingUpdates(CustomTestCase):
    def setUp(self):
        publish(
            ServerArgs(model_path="dummy", chunked_prefill_size=LAUNCH_CHUNK),
            role="scheduler",
        )
        self.addCleanup(reset_context)
        self.scheduler = SimpleNamespace(
            chunked_prefill_size=LAUNCH_CHUNK,
            page_size=64,
            truncation_align_size=None,
            prefill_decode_interval=0,
            _prefill_decode_interval_remaining=0,
            prefill_decode_interval_min_bs=0,
            require_mlp_sync=False,
            prefill_delayer=None,
            dynamic_chunk_sizer=None,
        )
        self.controller = SchedulerInternalStateController(
            scheduler=self.scheduler, record_step_time=False
        )

    def update(self, **server_args) -> bool:
        return self.controller.set_internal_state(
            SetInternalStateReq(server_args=server_args)
        ).updated

    def test_chunk_is_lowered_for_the_scheduler_only(self):
        self.assertTrue(self.update(chunked_prefill_size=4096))
        self.assertEqual(self.scheduler.chunked_prefill_size, 4096)
        # Buffers were sized from the launch value, which the config keeps.
        self.assertEqual(get_schedule().chunked_prefill_size, LAUNCH_CHUNK)
        state = {}
        self.controller._add_scheduling(state)
        self.assertEqual(state["effective_chunked_prefill_size"], 4096)
        # Back up to the launch value, and a whole float is a whole number.
        self.assertTrue(self.update(chunked_prefill_size=float(LAUNCH_CHUNK)))
        self.assertEqual(self.scheduler.chunked_prefill_size, LAUNCH_CHUNK)

    def test_chunk_refusals_leave_it_unchanged(self):
        for value in (LAUNCH_CHUNK * 2, 4000, 0, 2048.5, True):
            with self.subTest(value=value):
                self.assertFalse(self.update(chunked_prefill_size=value))
                self.assertEqual(self.scheduler.chunked_prefill_size, LAUNCH_CHUNK)

    def test_chunk_stays_at_or_above_the_truncation_alignment(self):
        self.scheduler.truncation_align_size = 2048
        self.assertFalse(self.update(chunked_prefill_size=1024))
        self.assertEqual(self.scheduler.chunked_prefill_size, LAUNCH_CHUNK)
        self.assertTrue(self.update(chunked_prefill_size=2048))
        self.assertEqual(self.scheduler.chunked_prefill_size, 2048)

    def test_chunk_refused_where_the_scheduler_does_not_own_it(self):
        cases = {
            "chunked prefill off": {"chunked_prefill_size": None},
            "dynamic chunking": {"dynamic_chunk_sizer": object()},
            "coalescing delayer": {"prefill_delayer": SimpleNamespace(coalesce=True)},
        }
        for name, attributes in cases.items():
            with self.subTest(name=name):
                scheduler = SimpleNamespace(**{**vars(self.scheduler), **attributes})
                controller = SchedulerInternalStateController(
                    scheduler=scheduler, record_step_time=False
                )
                updated = controller.set_internal_state(
                    SetInternalStateReq(server_args={"chunked_prefill_size": 4096})
                ).updated
                self.assertFalse(updated)
        decode = SimpleNamespace(disaggregation_mode="decode")
        with patch.object(internal_state, "get_disagg", return_value=decode):
            self.assertFalse(self.update(chunked_prefill_size=4096))

    def test_interval_and_min_bs_update_the_scheduler_and_the_config(self):
        self.scheduler._prefill_decode_interval_remaining = 150
        self.assertTrue(
            self.update(prefill_decode_interval=192, prefill_decode_interval_min_bs=8)
        )
        self.assertEqual(self.scheduler.prefill_decode_interval, 192)
        self.assertEqual(self.scheduler.prefill_decode_interval_min_bs, 8)
        self.assertEqual(get_schedule().prefill_decode_interval, 192)
        self.assertEqual(get_schedule().prefill_decode_interval_min_bs, 8)
        # A shorter interval does not wait out the rest of a longer one.
        self.assertEqual(self.scheduler._prefill_decode_interval_remaining, 150)
        self.assertTrue(self.update(prefill_decode_interval=64))
        self.assertEqual(self.scheduler._prefill_decode_interval_remaining, 64)
        self.assertTrue(self.update(prefill_decode_interval=0))
        self.assertEqual(self.scheduler._prefill_decode_interval_remaining, 0)

    def test_interval_refusals(self):
        self.assertFalse(self.update(prefill_decode_interval=-1))
        self.scheduler.require_mlp_sync = True
        self.assertFalse(self.update(prefill_decode_interval=64))
        self.assertFalse(self.update(prefill_decode_interval_min_bs=4))
        self.scheduler.require_mlp_sync = False
        self.scheduler.prefill_delayer = SimpleNamespace(coalesce=True)
        self.assertFalse(self.update(prefill_decode_interval=64))
        self.scheduler.prefill_delayer = SimpleNamespace(coalesce=False)
        self.assertTrue(self.update(prefill_decode_interval=64))

    def test_one_refused_key_applies_none(self):
        self.assertFalse(
            self.update(
                prefill_decode_interval=64, chunked_prefill_size=LAUNCH_CHUNK * 2
            )
        )
        self.assertEqual(self.scheduler.prefill_decode_interval, 0)
        self.assertEqual(self.scheduler.chunked_prefill_size, LAUNCH_CHUNK)


if __name__ == "__main__":
    unittest.main()
