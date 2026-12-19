# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Scheduler exit timeouts after request draining."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.managers import tokenizer_manager
from sglang.srt.rust_server import shutdown
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestSchedulerExitTimeout(CustomTestCase):
    def test_default_and_invalid_values(self):
        setting = envs.SGLANG_SCHEDULER_EXIT_TIMEOUT
        with setting.override(""):
            self.assertEqual(tokenizer_manager.scheduler_exit_timeout(), 15)
        for value in ("bad", -1, 0, float("nan"), float("inf")):
            with (
                self.subTest(value=value),
                setting.override(value),
                self.assertLogs(tokenizer_manager.logger, "WARNING"),
            ):
                self.assertEqual(tokenizer_manager.scheduler_exit_timeout(), 15)

    def test_scheduler_can_finish_after_the_default_deadline(self):
        self._wait_for_exit(timeout=30, expected=20)

    def test_shorter_deadline_still_bounds_a_stuck_scheduler(self):
        with self.assertLogs(tokenizer_manager.logger, "WARNING") as messages:
            self._wait_for_exit(timeout=2.5, expected=2.5)
        self.assertIn("12345", messages.output[0])

    def test_rust_launcher_uses_the_same_deadline_after_drain(self):
        process = mock.Mock(pid=12345)
        process.is_alive.side_effect = [True, True, False]
        with mock.patch.object(shutdown.socket, "socket"):
            drain = shutdown.RustServerSigtermDrain([process], [], None, "test")
        drain._sigterm_received = drain._drain_ended = True

        with (
            envs.SGLANG_SCHEDULER_EXIT_TIMEOUT.override(2.5),
            mock.patch.object(drain, "_poll_notify"),
            mock.patch.object(shutdown.multiprocessing.connection, "wait") as wait,
            mock.patch.object(shutdown, "time") as clock,
        ):
            clock.monotonic.side_effect = lambda: 2.5 * wait.call_count
            drain.wait()
        process.kill.assert_called_once_with()
        self.assertEqual(wait.call_count, 1)

    def _wait_for_exit(self, timeout, expected):
        now = 0.0

        def sleep(delay):
            nonlocal now
            now += delay

        def collect():
            return [SimpleNamespace(pid=12345)] if now < 20 else []

        with (
            envs.SGLANG_SCHEDULER_EXIT_TIMEOUT.override(timeout),
            mock.patch.object(
                tokenizer_manager,
                "time",
                SimpleNamespace(monotonic=lambda: now, sleep=sleep),
            ),
            mock.patch.object(
                tokenizer_manager, "collect_scheduler_processes", collect
            ),
        ):
            tokenizer_manager.wait_for_schedulers_to_exit()
        self.assertAlmostEqual(now, expected, delta=0.101)


if __name__ == "__main__":
    unittest.main()
