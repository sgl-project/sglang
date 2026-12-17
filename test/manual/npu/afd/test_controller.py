"""Local FFN controller tests. No devices or subprocesses are needed."""

import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from sglang.srt.hardware_backend.npu.afd import controller
from sglang.srt.hardware_backend.npu.afd.config import AFDConfig, Shape
from sglang.srt.hardware_backend.npu.afd.elastic import publish, register


class TestController(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = AFDConfig(2, 2, "127.0.0.1:29217", model_id="model", elastic_dir=tmp.name)
        publish(self.root / "current.json", asdict(cfg))
        self.shape = Shape(4096, 2048, 256, 6, 43, 10.0)
        publish(self.root / "shape.json", asdict(self.shape))
        env = patch.dict(
            os.environ, ASCEND_RT_VISIBLE_DEVICES="2,3,4,5", AFD_MODEL_ID="model"
        )
        env.start()
        self.addCleanup(env.stop)
        self.ctl = controller.Controller(self.root, "/model", [(2, 3, 4, 5)])
        self.client = TestClient(controller.make_app(self.ctl))
        self.args = {"role": "ffn", "new_data_parallel_size": 4, "drain_timeout": 8}

    def post(self, **overrides):
        return self.client.post("/scale_elastic_ep", json=self.args | overrides)

    def test_invalid(self):
        for bad in (
            {"role": "attention"},
            {"new_data_parallel_size": 3},
            {"new_data_parallel_size": True},
            {"drain_timeout": 0},
        ):
            self.assertEqual(self.post(**bad).status_code, 400)
        self.assertEqual(self.post(new_data_parallel_size=8).status_code, 503)
        with self.ctl.lock:
            self.assertEqual(self.post().status_code, 503)
        for pools in ([(2, 3), (3, 4)], [(1, 2)]):
            with self.assertRaises(ValueError):
                controller.Controller(self.root, "/model", pools)

    def test_early_exit(self):
        child = Mock()
        child.poll.return_value = 2
        with patch.object(self.ctl, "load", return_value=child):
            self.assertEqual(self.post().status_code, 503)
        self.assertFalse((self.root / "requested.json").exists())
        self.assertFalse(self.ctl.state()["degraded"])
        self.assertEqual(self.ctl.reserve(4), (2, 3, 4, 5))

    def test_retry_after_standby_exits(self):
        child = Mock()
        child.poll.return_value = None
        with (
            patch.object(self.ctl, "load", return_value=child),
            patch.object(controller, "ready", side_effect=RuntimeError("load failed")),
        ):
            self.assertEqual(self.post().status_code, 503)
        child.terminate.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "No free spare"):
            self.ctl.reserve(4)
        child.poll.return_value = -15
        self.assertEqual(self.ctl.reserve(4), (2, 3, 4, 5))

    def test_active_exit_blocks_next_scale(self):
        child = Mock()
        child.poll.return_value = None

        def standby(pool, cfg, port):
            for i in range(len(pool)):
                register(cfg, self.shape, i)
            return child

        def commit(cfg, timeout):
            publish(self.root / "current.json", asdict(cfg))
            (self.root / "requested.json").unlink()

        with (
            patch.object(self.ctl, "load", side_effect=standby) as load,
            patch.object(controller, "wait_for_pool", side_effect=commit),
        ):
            self.assertEqual(self.post().status_code, 200)
            self.assertFalse(self.ctl.state()["degraded"])
            child.poll.return_value = 1
            self.assertTrue(self.ctl.state()["degraded"])
            self.assertEqual(self.post(new_data_parallel_size=2).status_code, 503)
            load.assert_called_once()

    def test_late_timeout(self):
        child = Mock()
        child.poll.return_value = None

        def standby(pool, cfg, port):
            for i in range(len(pool)):
                register(cfg, self.shape, i)
            return child

        with (
            patch.object(self.ctl, "load", side_effect=standby),
            patch.object(
                controller, "wait_for_pool", side_effect=TimeoutError("pending")
            ),
        ):
            self.assertEqual(self.post().status_code, 408)
            self.assertEqual(self.post().status_code, 503)
        state = self.client.get("/is_scaling_elastic_ep").json()
        self.assertTrue(state["degraded"] and state["is_scaling"])
        child.terminate.assert_not_called()
        child.poll.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "No free spare"):
            self.ctl.reserve(4)


if __name__ == "__main__":
    unittest.main()
