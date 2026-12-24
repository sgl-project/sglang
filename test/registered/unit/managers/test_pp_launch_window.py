"""How far the first PP stage of a PD prefill server launches ahead of its GPU."""

import unittest

from sglang.srt.managers.scheduler_components.pp_launch_window import PPLaunchWindow
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Event:
    def __init__(self, name, waited):
        self.name = name
        self.waited = waited

    def synchronize(self):
        self.waited.append(self.name)


class TestPPLaunchWindow(unittest.TestCase):
    def _launch(self, limit, count):
        waited = []
        window = PPLaunchWindow.create(limit, is_first_stage=True)
        for i in range(count):
            window.wait()
            window.add(_Event(i, waited))
        window.wait()
        return waited

    def test_only_a_limited_first_stage_has_one(self):
        self.assertIsNone(PPLaunchWindow.create(0, is_first_stage=True))
        self.assertIsNone(PPLaunchWindow.create(1, is_first_stage=False))

    def test_waits_for_the_oldest_forwards(self):
        # One forward runs while the next batch is chosen.
        self.assertEqual(self._launch(1, 4), [0, 1, 2])
        self.assertEqual(self._launch(3, 4), [0])

    def test_an_idle_stage_does_not_wait(self):
        self.assertEqual(self._launch(1, 1), [])
        self.assertEqual(self._launch(2, 0), [])


if __name__ == "__main__":
    unittest.main()
