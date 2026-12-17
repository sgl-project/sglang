"""CPU tests for the optional FFN HTTP listener."""

import json
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from sglang.srt.hardware_backend.npu.afd.management import WorkerStatus


class TestWorkerStatus(unittest.TestCase):
    def setUp(self):
        self.worker = WorkerStatus(3, 60)
        self.worker.start(0, 2)
        self.addCleanup(self.worker.close)

    def send(self, path, method="GET", **headers):
        conn = HTTPConnection("127.0.0.1", self.worker.server.server_port, timeout=5)
        try:
            conn.request(method, path, headers=headers)
            res = conn.getresponse()
            return res.status, res.read()
        finally:
            conn.close()

    def test_lifecycle(self):
        self.assertEqual(self.send("/health")[0], 200)
        self.assertEqual(self.send("/ready")[0], 503)
        self.worker.phase = "connecting"
        self.worker.loading_progress(41, 1763)
        info = json.loads(self.send("/status")[1])
        self.assertEqual((info["loaded_experts"], info["total_experts"]), (41, 1763))
        self.assertEqual(self.send("/ready")[0], 503)
        self.worker.phase = "ready"
        self.worker.completed = 8
        self.worker.completed_batches = 1
        self.assertEqual(self.send("/ready")[0], 200)
        info = json.loads(self.send("/status")[1])
        self.assertEqual((info["shard"], info["completed_transactions"]), (3, 8))
        self.assertEqual(info["completed_batches"], 1)
        self.assertFalse(info["resources_released"])
        self.assertEqual(
            self.send("/stop", "POST", Origin="https://example.org")[0], 403
        )
        self.assertEqual(self.send("/stop", "POST", Host="example.org")[0], 403)
        self.assertEqual(self.send("/stop")[0], 404)
        self.assertIsNone(self.worker.stop_at)
        code, body = self.send("/stop", "POST")
        info = json.loads(body)
        self.assertEqual(code, 202)
        self.assertEqual(info["phase"], "stopping")
        self.assertFalse(info["ready"])
        self.assertEqual(self.send("/ready")[0], 503)
        when = self.worker.stop_at
        self.send("/stop", "POST")
        self.assertEqual(self.worker.stop_at, when)

    def test_rank_report(self):
        with tempfile.TemporaryDirectory() as root:
            self.worker.status_file = Path(root) / "results" / "run.json"
            self.worker.phase = "stopped"
            self.worker.resources_released = True
            self.worker.report()
            data = json.loads((Path(root) / "results" / "run-rank-3.json").read_text())
            self.assertEqual(data, self.worker.snapshot())
            self.assertTrue(data["resources_released"])
            self.assertEqual(self.send("/health")[0], 503)

    def test_failure_exit_even_if_report_fails(self):
        with (
            patch.object(self.worker, "report", side_effect=OSError),
            patch("os._exit", side_effect=SystemExit) as exit_process,
            self.assertRaises(SystemExit),
        ):
            self.worker.abort("timeout")
        exit_process.assert_called_once_with(1)
        self.assertFalse(self.worker.resources_released)

    def test_stop_while_loading(self):
        self.worker.phase = "loading"
        self.worker.loading_progress(8, 16)
        self.worker.request_stop()
        with self.assertRaises(InterruptedError):
            self.worker.loading_progress(16, 16)
        self.assertEqual(self.worker.loaded_experts, 8)
        self.assertEqual(self.worker.snapshot()["phase"], "stopping")

    def test_parameter_views(self):
        import torch

        weights = torch.zeros(12, dtype=torch.bfloat16)
        scales = torch.ones(6, dtype=torch.float32)
        self.worker.record_parameters([weights[:4], weights[4:], scales])
        self.assertEqual(json.loads(self.send("/status")[1])["parameter_bytes"], 48)

    def test_shutdown_deadline(self):
        worker = WorkerStatus(0, 5)
        with patch.object(worker, "abort") as abort:
            worker.request_stop()
            worker.check_timeout()
            abort.assert_not_called()
            worker.stop_at -= 6
            worker.check_timeout()
            abort.assert_called_once()
            worker.resources_released = True
            worker.check_timeout()
            abort.assert_called_once()

    def test_invalid(self):
        for value in (float("inf"), 0, -1, float("nan")):
            with self.assertRaises(ValueError):
                WorkerStatus(0, value)
        with self.assertRaises(ValueError):
            WorkerStatus(1, 60).start(65535, 1)


if __name__ == "__main__":
    unittest.main()
