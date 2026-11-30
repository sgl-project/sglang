"""CPU tests for ownership of a server launched by a benchmark."""

import unittest
from unittest.mock import Mock, patch

from sglang.benchmark import endpoint
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestBenchmarkEndpoint(unittest.TestCase):
    def setUp(self):
        self.server_args = Mock(host="127.0.0.1", port=30000)
        self.launch_server = Mock()
        self.process = Mock(pid=1234)
        self.process.is_alive.return_value = True
        for target, name, kwargs in (
            (
                endpoint.multiprocessing,
                "get_context",
                {"return_value": Mock(Process=Mock(return_value=self.process))},
            ),
            (endpoint, "kill_process_tree", {}),
            (endpoint, "server_is_up", {}),
        ):
            patcher = patch.object(target, name, **kwargs)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)

    def test_interrupted_startup_cleans_up_spawned_server(self):
        self.server_is_up.side_effect = [False, KeyboardInterrupt]

        with self.assertRaises(KeyboardInterrupt):
            endpoint.launch_or_reuse_server(self.launch_server, self.server_args)

        self.process.start.assert_called_once()
        self.kill_process_tree.assert_called_once_with(self.process.pid)
        self.process.join.assert_called_once_with()

    def test_successful_startup_hands_server_to_caller(self):
        self.server_is_up.side_effect = [False, True]

        process, url = endpoint.launch_or_reuse_server(
            self.launch_server, self.server_args
        )

        self.assertIs(process, self.process)
        self.assertEqual(url, "http://127.0.0.1:30000")
        self.kill_process_tree.assert_not_called()
        self.process.join.assert_not_called()

    def test_startup_timeout_cleans_up_spawned_server(self):
        self.server_is_up.return_value = False

        with patch.object(endpoint, "DEFAULT_TIMEOUT", 0):
            with self.assertRaises(TimeoutError):
                endpoint.launch_or_reuse_server(self.launch_server, self.server_args)

        self.kill_process_tree.assert_called_once_with(self.process.pid)


if __name__ == "__main__":
    unittest.main()
