"""CPU tests for the optional FFN HTTP listener."""

import json
import unittest
from http.client import HTTPConnection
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
        self.worker.phase = "pairing"
        self.assertEqual(self.send("/ready")[0], 503)
        self.worker.phase = "serving"
        self.worker.completed = 8
        self.assertEqual(self.send("/ready")[0], 200)
        info = json.loads(self.send("/status")[1])
        self.assertEqual((info["shard"], info["completed_transactions"]), (3, 8))
        self.assertFalse(info["resources_released"])
        self.assertEqual(
            self.send("/stop", "POST", Origin="https://example.org")[0], 403
        )
        self.assertEqual(self.send("/stop", "POST", Host="example.org")[0], 403)
        self.assertEqual(self.send("/stop")[0], 404)
        self.assertIsNone(self.worker.stop_at)
        self.assertEqual(self.send("/stop", "POST")[0], 202)
        self.assertEqual(self.send("/ready")[0], 503)
        when = self.worker.stop_at
        self.send("/stop", "POST")
        self.assertEqual(self.worker.stop_at, when)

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
