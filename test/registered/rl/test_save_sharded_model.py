"""End-to-end test for the /save_sharded_model HTTP endpoint: save the served
weights after an update, reload them with --load-format sharded_state, and get the same
greedy output."""

import glob
import os
import tempfile
import unittest

import requests
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from sglang.srt.utils import MultiprocessingSerializer, kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=120, stage="extra-a", runner_config="1-gpu-small")

_MODEL_NAME = "Qwen/Qwen3-0.6B"
_TP_SIZE = 1
_UPDATED_LAYER = "model.layers.5.mlp"
_PART_BYTES = 256 * 1024**2
_UP_PROJ_SHAPE = (3072, 1024)  # intermediate_size, hidden_size
_UPDATED_VALUE = 0.001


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

    def _update_up_proj(self, value: float):
        # sglang's loader writes the unfused HF name onto the up half of gate_up_proj.
        tensor = torch.full(_UP_PROJ_SHAPE, value, dtype=torch.bfloat16, device="cuda")
        res = self._post(
            "/update_weights_from_tensor",
            {
                "serialized_named_tensors": [
                    MultiprocessingSerializer.serialize(
                        [(f"{_UPDATED_LAYER}.up_proj.weight", tensor)], output_str=True
                    )
                ]
                * _TP_SIZE,
                "flush_cache": True,
            },
        )
        self.assertEqual(res.status_code, 200, res.text)

    def _assert_saved_up_proj(self, save_dir: str, value: float):
        key = f"{_UPDATED_LAYER}.gate_up_proj.weight"
        for rank in range(_TP_SIZE):
            for file in glob.glob(f"{save_dir}/model-rank-{rank}-part-*.safetensors"):
                with safe_open(file, framework="pt") as f:
                    if key in f.keys():
                        gate_up = f.get_tensor(key)
            up = gate_up[gate_up.shape[0] // 2 :]
            self.assertTrue(torch.all(up == value), f"rank {rank}")

    def test_save_and_reload(self):
        save_dir = os.path.join(self.tmp.name, "sharded")
        self._launch(
            _MODEL_NAME,
            [
                "--tp-size",
                str(_TP_SIZE),
                "--enable-memory-saver",
                "--enable-weights-cpu-backup",
            ],
        )

        # Released weights must be refused, not saved.
        res = self._post("/release_memory_occupation", {"tags": ["weights"]})
        self.assertEqual(res.status_code, 200, res.text)
        res = self._post("/save_sharded_model", {"path": save_dir})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("released", res.json()["message"])
        res = self._post("/resume_memory_occupation", {"tags": ["weights"]})
        self.assertEqual(res.status_code, 200, res.text)

        # A save inside a weight-update session would capture half-streamed weights.
        res = self._post("/begin_weight_update", {})
        self.assertEqual(res.status_code, 200, res.text)
        res = self._post("/save_sharded_model", {"path": save_dir})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("weight-update session", res.json()["message"])
        self._update_up_proj(_UPDATED_VALUE)
        res = self._post("/end_weight_update", {})
        self.assertEqual(res.status_code, 200, res.text)
        expected = self._greedy()

        # A failed save reports success=False and leaves the server serving.
        blocker = os.path.join(self.tmp.name, "a_file")
        open(blocker, "w").close()
        res = self._post("/save_sharded_model", {"path": blocker})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertFalse(res.json()["success"])

        res = self._post("/save_sharded_model", {"path": save_dir, "max_size": 0})
        self.assertEqual(res.status_code, 400, res.text)

        # A stale part from an earlier, larger save must not survive; the save
        # is split into parts so the reload below covers a multi-part checkpoint.
        os.makedirs(save_dir)
        open(f"{save_dir}/model-rank-0-part-99.safetensors", "w").close()
        res = self._post(
            "/save_sharded_model", {"path": save_dir, "max_size": _PART_BYTES}
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json(), {"success": True, "message": "Success."})
        for rank in range(_TP_SIZE):
            parts = glob.glob(f"{save_dir}/model-rank-{rank}-part-*.safetensors")
            self.assertGreater(len(parts), 1)
            self.assertEqual(
                sorted(parts),
                sorted(
                    f"{save_dir}/model-rank-{rank}-part-{i}.safetensors"
                    for i in range(len(parts))
                ),
            )
        self._assert_saved_up_proj(save_dir, _UPDATED_VALUE)
        self.assertEqual(self._greedy(), expected)
        self._stop()

        snapshot_download(
            _MODEL_NAME,
            local_dir=save_dir,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"],
        )
        self._launch(
            save_dir, ["--tp-size", str(_TP_SIZE), "--load-format", "sharded_state"]
        )
        self.assertEqual(self._greedy(), expected)


if __name__ == "__main__":
    unittest.main()
