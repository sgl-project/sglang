import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

from sglang.srt.hardware_backend.npu.modules.engram_ssd import _select_connection
from sglang.test.test_utils import CustomTestCase


class WorkerConnectionTest(CustomTestCase):
    def choose(self, cfg, size=2, rank=1):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "connections.json"
            p.write_text(json.dumps(cfg))
            return _select_connection(p, SimpleNamespace(tp_size=size, tp_rank=rank))

    def config(self):
        return {
            "format": "engram_ssd_connections_v1",
            "data_bytes": 4096,
            "library": "library.so",
            "workers": [
                {"tp_rank": i, "endpoint": f"ep{i}", "physical_device": i, "device": i}
                for i in range(2)
            ],
        }

    def test_select_rank(self):
        result = self.choose(self.config())
        self.assertEqual(result["endpoint"], "ep1")
        self.assertEqual(result["data_bytes"], 4096)
        self.assertNotIn("workers", result)

    def test_single_worker_compatibility(self):
        self.assertEqual(self.choose({"endpoint": "ep"}, 1, 0), {"endpoint": "ep"})

    def test_no_shared_legacy_endpoint(self):
        with self.assertRaises(ValueError):
            self.choose({"endpoint": "ep"})

    def test_duplicate_endpoints_and_devices(self):
        for key in ("endpoint", "physical_device", "tp_rank"):
            with self.subTest(key=key):
                cfg = self.config()
                cfg["workers"][1][key] = cfg["workers"][0][key]
                with self.assertRaises(ValueError):
                    self.choose(cfg)

    def test_missing_workers(self):
        cfg = self.config()
        cfg["workers"].pop()
        with self.assertRaises(ValueError):
            self.choose(cfg)


if __name__ == "__main__":
    unittest.main()
