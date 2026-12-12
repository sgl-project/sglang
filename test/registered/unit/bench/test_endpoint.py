import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.benchmark import endpoint
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEndpointStartup(CustomTestCase):
    def setUp(self):
        self.args = SimpleNamespace(host="127.0.0.1", port=30000, resolve_once=Mock())
        self.proc = Mock(pid=1234, exitcode=1)
        self.proc.is_alive.return_value = True
        context = self.enterContext(
            patch.object(endpoint.multiprocessing, "get_context")
        )
        context.return_value.Process.return_value = self.proc
        self.kill = self.enterContext(patch.object(endpoint, "kill_process_tree"))
        self.probe = self.enterContext(patch.object(endpoint, "server_is_up"))

    def test_interrupted_startup_cleans_up_and_preserves_error(self):
        for error in (KeyboardInterrupt(), RuntimeError("probe failed")):
            with self.subTest(error=type(error).__name__):
                self.kill.reset_mock()
                self.probe.side_effect = [False, error]
                with self.assertRaises(type(error)) as raised:
                    endpoint.launch_or_reuse_server(Mock(), self.args)
                self.assertIs(raised.exception, error)
                self.kill.assert_called_once_with(self.proc.pid)

    def test_interrupted_process_start_cleans_up(self):
        for pid in (1234, None):
            with self.subTest(pid=pid):
                self.kill.reset_mock()
                self.proc.pid = pid
                self.probe.return_value = False
                self.proc.start.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    endpoint.launch_or_reuse_server(Mock(), self.args)
                self.assertEqual(self.kill.call_count, int(pid is not None))

    def test_probes_and_sleep_share_remaining_startup_budget(self):
        now = [0.0]
        timeouts = []
        sleeps = []

        def probe(url, timeout=600):
            timeouts.append(timeout)
            now[0] += timeout
            return False

        def sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        self.probe.side_effect = probe
        with (
            patch.object(endpoint, "DEFAULT_TIMEOUT", 18),
            patch.object(endpoint.time, "monotonic", side_effect=lambda: now[0]),
            patch.object(endpoint.time, "time", side_effect=lambda: now[0]),
            patch.object(endpoint.time, "sleep", side_effect=sleep),
            self.assertRaisesRegex(TimeoutError, "Server failed to start"),
        ):
            endpoint.launch_or_reuse_server(Mock(), self.args)

        # The first five-second probe checks for an existing server.
        self.assertEqual(timeouts, [5, 5, 3])
        self.assertEqual(sum(sleeps), 10)
        self.assertEqual(now[0], 5 + 18)
        self.kill.assert_called_once_with(self.proc.pid)

    def test_success_and_reuse_transfer_ownership_without_cleanup(self):
        for probes, expected in (
            ([True], None),
            ([False, True], self.proc),
        ):
            with self.subTest(reused=expected is None):
                self.probe.side_effect = probes
                proc, url = endpoint.launch_or_reuse_server(Mock(), self.args)
                self.assertIs(proc, expected)
                self.assertEqual(url, "http://127.0.0.1:30000")
                self.kill.assert_not_called()

    def test_dead_process_reports_exit_code(self):
        self.probe.return_value = False
        self.proc.is_alive.return_value = False
        with self.assertRaisesRegex(RuntimeError, r"exit code 1"):
            endpoint.launch_or_reuse_server(Mock(), self.args)


if __name__ == "__main__":
    unittest.main()
