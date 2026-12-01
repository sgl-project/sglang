"""End-to-end test for the /save_sharded_model HTTP endpoint: save the served
weights, reload them with --load-format sharded_state, and get the same greedy output."""

import glob
import os
import tempfile
import unittest

import requests
from huggingface_hub import snapshot_download

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=120, stage="extra-a", runner_config="1-gpu-small")

_MODEL_NAME = "Qwen/Qwen3-0.6B"


class TestSaveShardedModel(CustomTestCase):
    def setUp(self):
        self.url = DEFAULT_URL_FOR_TEST
        self.process = None
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        if self.process is not None:
            kill_process_tree(self.process.pid)
        self.tmp.cleanup()

    def _launch(self, model_path, other_args=()):
        self.process = popen_launch_server(
            model_path,
            self.url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--mem-fraction-static", "0.5", *other_args],
        )

    def _stop(self):
        kill_process_tree(self.process.pid)
        self.process = None

    def _post(self, route, body):
        return requests.post(f"{self.url}{route}", json=body, timeout=300)

    def _greedy(self):
        res = self._post(
            "/generate",
            {
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()["text"]

    def test_save_and_reload(self):
        save_dir = os.path.join(self.tmp.name, "sharded")
        self._launch(
            _MODEL_NAME, ["--enable-memory-saver", "--enable-weights-cpu-backup"]
        )
        expected = self._greedy()

        # Released weights must be refused, not saved.
        res = self._post("/release_memory_occupation", {"tags": ["weights"]})
        self.assertEqual(res.status_code, 200, res.text)
        res = self._post("/save_sharded_model", {"path": save_dir})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertFalse(res.json()["success"])
        self.assertIn("released", res.json()["message"])
        res = self._post("/resume_memory_occupation", {"tags": ["weights"]})
        self.assertEqual(res.status_code, 200, res.text)

        # A failed save reports success=False and leaves the server serving.
        blocker = os.path.join(self.tmp.name, "a_file")
        open(blocker, "w").close()
        res = self._post("/save_sharded_model", {"path": blocker})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertFalse(res.json()["success"])

        res = self._post(
            "/save_sharded_model",
            {"path": save_dir, "pattern": None, "max_size": None},
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json(), {"success": True, "message": "Success."})
        self.assertEqual(
            [os.path.basename(f) for f in glob.glob(f"{save_dir}/*.safetensors")],
            ["model-rank-0-part-0.safetensors"],
        )
        self.assertEqual(self._greedy(), expected)
        self._stop()

        snapshot_download(
            _MODEL_NAME,
            local_dir=save_dir,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"],
        )
        self._launch(save_dir, ["--load-format", "sharded_state"])
        self.assertEqual(self._greedy(), expected)


if __name__ == "__main__":
    unittest.main()
