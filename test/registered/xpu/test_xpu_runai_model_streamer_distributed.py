"""Distributed Run:ai streaming over XCCL must engage on XPU and load correct weights.

XCCL support landed in runai-model-streamer 0.18.0. Older releases only distribute
over NCCL and silently fall back on XPU, so the test skips on them rather than
reporting a fallback as a failure of this change.

Usage:
python3 -m unittest test_xpu_runai_model_streamer_distributed.TestXPURunaiDistributedStreaming
"""

import json
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version

import requests
from packaging.version import Version

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_xpu_ci(est_time=300, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)

PROMPTS = [
    "The capital of France is",
    "The future of AI is",
]
SAMPLING_PARAMS = {"temperature": 0, "max_new_tokens": 16}
# Logged by runai_model_streamer's DistributedStreamer on rank 0 once the
# broadcast path is taken; every fallback logs "fallback to non distributed".
DISTRIBUTED_LOG = "Using distributed streaming between 2 processes"
FALLBACK_LOG = "fallback to non distributed streaming"


MIN_XCCL_STREAMER_VERSION = Version("0.18.0")


def _installed_streamer_version() -> Version | None:
    try:
        return Version(version("runai-model-streamer"))
    except PackageNotFoundError:
        return None


STREAMER_VERSION = _installed_streamer_version()


def _generate(load_args: list[str]) -> tuple[list[str], str]:
    with tempfile.TemporaryFile("w+") as stdout, tempfile.TemporaryFile("w+") as stderr:
        process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--device", "xpu", "--tp-size", "2", *load_args],
            env={
                "RUNAI_STREAMER_LOG_LEVEL": "INFO",
                "RUNAI_STREAMER_LOG_TO_STDERR": "1",
            },
            return_stdout_stderr=(stdout, stderr),
        )
        try:
            response = requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={"text": PROMPTS, "sampling_params": SAMPLING_PARAMS},
            )
            response.raise_for_status()
        finally:
            kill_process_tree(process.pid)
        stdout.seek(0)
        stderr.seek(0)
        logs = stdout.read() + stderr.read()
    return [output["text"] for output in response.json()], logs


@unittest.skipUnless(
    STREAMER_VERSION is not None and STREAMER_VERSION >= MIN_XCCL_STREAMER_VERSION,
    f"XCCL distributed streaming needs runai-model-streamer>={MIN_XCCL_STREAMER_VERSION}, "
    f"found {STREAMER_VERSION}",
)
class TestXPURunaiDistributedStreaming(CustomTestCase):
    def test_distributed_streaming_matches_default_loader(self):
        expected, _ = _generate(["--load-format", "auto"])
        actual, logs = _generate(
            [
                "--load-format",
                "runai_streamer",
                "--model-loader-extra-config",
                json.dumps({"distributed": True}),
            ]
        )
        self.assertIn(DISTRIBUTED_LOG, logs)
        self.assertNotIn(FALLBACK_LOG, logs)
        self.assertTrue(all(expected), expected)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
