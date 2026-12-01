"""The two scheduling facts published for each event loop's config:
`next_step_launches_before_result` and `max_forwards_in_flight`."""

import unittest
from unittest.mock import patch

from sglang.srt.runtime_context import get_context, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSchedulingFacts(CustomTestCase):
    def test_facts_per_event_loop(self):
        # PP resolves with overlap off; the PP rows publish it that way.
        loops = {
            # name: (config, next_step_launches_before_result, max_forwards_in_flight)
            "normal": (dict(disable_overlap_schedule=True), False, 0),
            "overlap": (dict(disable_overlap_schedule=False), True, 1),
            "pp2": (dict(disable_overlap_schedule=True, pp_size=2), False, 1),
            "pp3_async2": (
                dict(disable_overlap_schedule=True, pp_size=3, pp_async_batch_depth=2),
                False,
                4,
            ),
        }
        for name, (config, lags, in_flight) in loops.items():
            with self.subTest(loop=name), get_context().override_server_args(**config):
                self.assertIs(get_schedule().next_step_launches_before_result, lags)
                self.assertEqual(get_schedule().max_forwards_in_flight, in_flight)

    def test_mlx_overlap_loop_publishes_neither(self):
        # MLX runs its own overlap loop on mx.async_eval, outside both facts.
        with (
            patch("sglang.srt.hardware_backend.mlx.runtime.use_mlx", return_value=True),
            get_context().override_server_args(disable_overlap_schedule=False),
        ):
            self.assertFalse(get_schedule().next_step_launches_before_result)
            self.assertEqual(get_schedule().max_forwards_in_flight, 0)

    def test_pp_loop_is_selected_before_the_overlap_loop(self):
        with get_context().override_server_args(
            disable_overlap_schedule=False, pp_size=2
        ):
            self.assertFalse(get_schedule().next_step_launches_before_result)
            self.assertEqual(get_schedule().max_forwards_in_flight, 1)


if __name__ == "__main__":
    unittest.main()
