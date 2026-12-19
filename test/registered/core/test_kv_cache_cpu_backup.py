"""The KV cache CPU backup across release and resume on a single device.

With ``--enable-kv-cache-cpu-backup``, ``/release_memory_occupation`` copies the
KV cache to pinned host memory and ``/resume_memory_occupation`` restores it
together with the radix tree: a prompt cached before the release is still a
cache hit afterwards. Without the flag the release flushes the prefix cache.
"""

import time
import unittest

import requests

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import (
    ADMIN_HEADERS_FOR_TEST,
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=240, stage="base-a", runner_config="1-gpu-small")
register_ppu_ci(est_time=480, suite="extra-test-1-gpu-ppu")

PROMPT = " ".join(
    f"Step {i}: count the boxes on shelf {i % 7} and write down the total."
    for i in range(80)
)


def _memory_saver_installed() -> bool:
    try:
        import torch_memory_saver  # noqa: F401
    except ImportError:
        return False
    return True


class _ReleaseAndResumeMixin:
    enable_kv_cache_cpu_backup: bool

    @classmethod
    def setUpClass(cls):
        if not _memory_saver_installed():
            raise unittest.SkipTest("torch-memory-saver is not installed")
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--mem-fraction-static",
            "0.7",
            "--max-running-requests",
            "4",
            "--enable-memory-saver",
        ]
        if cls.enable_kv_cache_cpu_backup:
            other_args.append("--enable-kv-cache-cpu-backup")
        # The release and resume endpoints require the admin key.
        other_args.extend(ADMIN_LAUNCH_ARGS_FOR_TEST)
        cls.process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def _generate(self, text: str) -> dict:
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def _release_and_resume(self):
        # The scheduler retires a request shortly after answering it.
        for route in ("release_memory_occupation", "resume_memory_occupation"):
            deadline = time.monotonic() + 30
            while True:
                response = requests.post(
                    self.base_url + f"/{route}",
                    json={"tags": [GPU_MEMORY_TYPE_KV_CACHE]},
                    headers=ADMIN_HEADERS_FOR_TEST,
                    timeout=600,
                )
                if response.ok or time.monotonic() > deadline:
                    response.raise_for_status()
                    break
                time.sleep(1)


class TestKVCacheCPUBackup(_ReleaseAndResumeMixin, CustomTestCase):
    enable_kv_cache_cpu_backup = True

    def test_prefix_cache_survives_release_and_resume(self):
        before = self._generate(PROMPT)

        self._release_and_resume()

        after = self._generate(PROMPT)
        self.assertGreater(
            after["meta_info"]["cached_tokens"],
            0,
            "The radix tree was not restored with the KV cache",
        )
        self.assertEqual(after["text"], before["text"])

    def test_output_is_unchanged_by_release_and_resume(self):
        before = self._generate("The capital of France is")["text"]

        self._release_and_resume()

        self.assertEqual(self._generate("The capital of France is")["text"], before)


class TestReleaseWithoutBackupFlushesPrefixCache(
    _ReleaseAndResumeMixin, CustomTestCase
):
    enable_kv_cache_cpu_backup = False

    def test_prefix_cache_is_flushed(self):
        self._generate(PROMPT)

        self._release_and_resume()

        after = self._generate(PROMPT)
        self.assertEqual(after["meta_info"]["cached_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
