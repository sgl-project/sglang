"""HiCache load-back ring of LayerDoneCounter under pipeline parallelism."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import LayerDoneCounter
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Load:
    """A ring slot whose last-layer event reports whether its load has finished."""

    def __init__(self, num_layers):
        self.done = True
        self.finish_event = SimpleNamespace(query=lambda: self.done)


class TestLayerDoneCounter(CustomTestCase):
    def test_pp_stage_never_reuses_a_running_load_back(self):
        """A PP stage keeps pp_size + pp_async_batch_depth micro-batches in flight, and
        each may hold a load-back that has not finished; starting the next batch's
        load-back must not take a slot whose load is still running."""
        pp_size, depth = 4, 1
        with (
            patch.object(cache_controller, "LayerLoadingEvent", _Load),
            get_parallel().override(pp_size=pp_size, pp_async_batch_depth=depth),
        ):
            counter = LayerDoneCounter(num_layers=2)
        in_flight = deque()
        for _ in range(4 * (pp_size + depth)):
            if len(in_flight) == pp_size + depth:
                # The oldest micro-batch finished, so its forward consumed its load.
                counter.events[in_flight.popleft()].done = True
            slot = counter.update_producer()
            counter.events[slot].done = False
            in_flight.append(slot)


if __name__ == "__main__":
    unittest.main()
