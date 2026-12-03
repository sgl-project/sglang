"""NPU end-to-end coverage for embedding prefill without a physical KV pool."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_PATH = os.environ.get("SGLANG_PREFILL_ONLY_TEST_MODEL_PATH", MODEL_ID)
register_npu_ci(est_time=600, suite="extra-b-test-1-npu-a3")


class TestNpuPrefillOnlyDisableKvCache(CustomTestCase):
    prompts = [
        "cat",
        "blue sky",
        "red apple",
        "NPU inference",
        "SGLang",
    ]

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = None
        cls.log_handles = None

    @classmethod
    def tearDownClass(cls):
        cls._stop_server()

    @classmethod
    def _stop_server(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
            cls.process = None
        if cls.log_handles is not None:
            for handle in cls.log_handles:
                handle.flush()
                handle.close()
            cls.log_handles = None

    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory(prefix="sglang_npu_prefill_only_")
        self.log_dir = Path(self._temp_dir.name)

    def tearDown(self):
        self._stop_server()
        self._temp_dir.cleanup()

    def _start_server(self, skip_kv_cache):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        mode = "on" if skip_kv_cache else "off"
        stdout_file = (self.log_dir / f"npu_prefill_only_{mode}.stdout.log").open(
            "w", buffering=1
        )
        stderr_file = (self.log_dir / f"npu_prefill_only_{mode}.stderr.log").open(
            "w", buffering=1
        )
        self.__class__.log_handles = (stdout_file, stderr_file)
        other_args = [
            "--attention-backend",
            "ascend",
            "--is-embedding",
            "--chunked-prefill-size",
            "-1",
            "--disable-radix-cache",
        ]
        if skip_kv_cache:
            other_args.append("--prefill-only-disable-kv-cache")
        self.__class__.process = popen_launch_server(
            MODEL_PATH,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            return_stdout_stderr=(stdout_file, stderr_file),
        )

    def _request_embeddings(self, prompts):
        response = requests.post(
            self.base_url + "/v1/embeddings",
            json={"model": MODEL_ID, "input": prompts},
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        return np.asarray([item["embedding"] for item in data], dtype=np.float32)

    def _measure_items_per_second(self):
        started = time.perf_counter()
        deadline = started + 8.0

        def worker(worker_index):
            prompts_per_request = [
                self.prompts[(worker_index * 4 + offset) % len(self.prompts)]
                for offset in range(4)
            ]
            completed = 0
            with requests.Session() as session:
                while time.perf_counter() < deadline:
                    response = session.post(
                        self.base_url + "/v1/embeddings",
                        json={"model": MODEL_ID, "input": prompts_per_request},
                        timeout=120,
                    )
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"Embedding request failed with HTTP "
                            f"{response.status_code}: {response.text}"
                        )
                    completed += len(response.json()["data"])
            return completed

        with ThreadPoolExecutor(max_workers=8) as executor:
            counts = list(executor.map(worker, range(8)))
        elapsed = time.perf_counter() - started
        return sum(counts) / elapsed

    def _run_mode(self, skip_kv_cache):
        torch.npu.synchronize()
        free_before_gb = torch.npu.mem_get_info()[0] / (1024**3)
        self._start_server(skip_kv_cache)
        torch.npu.synchronize()
        free_after_start_gb = torch.npu.mem_get_info()[0] / (1024**3)
        embeddings = self._request_embeddings(self.prompts)
        items_per_second = self._measure_items_per_second()
        self._stop_server()
        torch.npu.synchronize()
        free_after_stop_gb = torch.npu.mem_get_info()[0] / (1024**3)

        mode = "on" if skip_kv_cache else "off"
        stdout = (self.log_dir / f"npu_prefill_only_{mode}.stdout.log").read_text()
        stderr = (self.log_dir / f"npu_prefill_only_{mode}.stderr.log").read_text()
        return {
            "free_before_gb": free_before_gb,
            "free_after_start_gb": free_after_start_gb,
            "free_after_stop_gb": free_after_stop_gb,
            "items_per_second": items_per_second,
            "embeddings": embeddings,
            "stdout": stdout,
            "stderr": stderr,
        }

    def test_flag_off_and_on_embedding_parity_memory_and_throughput(self):
        flag_off = self._run_mode(skip_kv_cache=False)
        flag_on = self._run_mode(skip_kv_cache=True)

        similarities = np.sum(flag_off["embeddings"] * flag_on["embeddings"], axis=1)
        similarities /= np.linalg.norm(flag_off["embeddings"], axis=1)
        similarities /= np.linalg.norm(flag_on["embeddings"], axis=1)
        max_abs_diff = float(
            np.max(np.abs(flag_off["embeddings"] - flag_on["embeddings"]))
        )
        off_retrieval = np.argmax(
            flag_off["embeddings"] @ flag_off["embeddings"].T, axis=1
        )
        on_retrieval = np.argmax(
            flag_on["embeddings"] @ flag_on["embeddings"].T, axis=1
        )

        print(
            "PARITY_METRICS",
            json.dumps(
                {
                    "cosines": similarities.tolist(),
                    "min_cosine": float(np.min(similarities)),
                    "max_abs_diff": max_abs_diff,
                    "flag_off_items_per_second": flag_off["items_per_second"],
                    "flag_on_items_per_second": flag_on["items_per_second"],
                    "flag_off_free_after_start_gb": flag_off["free_after_start_gb"],
                    "flag_on_free_after_start_gb": flag_on["free_after_start_gb"],
                }
            ),
        )
        self.assertGreaterEqual(float(np.min(similarities)), 0.9999)
        self.assertLessEqual(max_abs_diff, 5e-3)
        np.testing.assert_array_equal(off_retrieval, on_retrieval)
        self.assertIn(
            "KV Cache skipped (no-op pool). Logical #tokens:",
            flag_on["stdout"] + flag_on["stderr"],
        )
        self.assertGreater(
            flag_on["free_after_start_gb"], flag_off["free_after_start_gb"]
        )
        self.assertGreaterEqual(
            flag_on["items_per_second"], flag_off["items_per_second"] * 0.95
        )

        results = {
            "model": MODEL_ID,
            "min_cosine": float(np.min(similarities)),
            "max_abs_diff": max_abs_diff,
            "top1_retrieval_match": bool(np.array_equal(off_retrieval, on_retrieval)),
            "flag_off": {
                key: value
                for key, value in flag_off.items()
                if key not in ("embeddings", "stdout", "stderr")
            },
            "flag_on": {
                key: value
                for key, value in flag_on.items()
                if key not in ("embeddings", "stdout", "stderr")
            },
        }
        print(json.dumps(results, indent=2))

    def test_fp8_kv_cache_is_rejected_during_startup(self):
        command = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            MODEL_PATH,
            "--attention-backend",
            "ascend",
            "--is-embedding",
            "--chunked-prefill-size",
            "-1",
            "--disable-radix-cache",
            "--prefill-only-disable-kv-cache",
            "--kv-cache-dtype",
            "fp8_e4m3",
        ]
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("FP8 KV cache on Ascend", result.stdout)


if __name__ == "__main__":
    unittest.main()
