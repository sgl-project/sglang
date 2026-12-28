"""VMM clients must match checkpoint loads and outlive other mapping owners."""

import io
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import psutil
import requests
import torch

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.utils import kill_process_tree
from sglang.srt.weight_cache.protocol import (
    get_ready_path,
    get_socket_path,
    handshake_with_daemon,
    recv_msg,
    send_msg,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TARGET_MODEL_EAGLE_DP_ATTN,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=800, stage="extra-a", runner_config="2-gpu-large")
register_cuda_ci(est_time=140, stage="extra-a", runner_config="1-gpu-small")

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "The capital of France is",
    "Hello, my name is",
    "The future of AI is",
]


def _query_daemon(device_uuid):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(30)
        conn.connect(get_socket_path(device_uuid))
        handshake_with_daemon(conn)
        send_msg(conn, {"type": "query_config", "accept_snapshot": True})
        return recv_msg(conn)


class _WeightCacheTest(CustomTestCase):
    model_override = None
    tp_size = 1
    pp_size = 1
    timeout = DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH
    daemon_args: ClassVar[list[str]] = []
    server_args: ClassVar[list[str]] = []

    def setUp(self):
        super().setUp()
        ranks = self.tp_size * self.pp_size
        if torch.cuda.device_count() < ranks:
            self.skipTest(f"Requires {ranks} visible CUDA device(s)")
        self.model = self.model_override or DEFAULT_MODEL
        self.devices = [current_platform.get_device_uuid(i) for i in range(ranks)]
        self.parallel_args = [
            "--tp-size",
            str(self.tp_size),
            "--pp-size",
            str(self.pp_size),
        ]
        directory = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))
        self.enterContext(
            envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.override(
                directory + "/{device_uuid}.sock"
            )
        )
        self.enterContext(
            envs.SGLANG_WEIGHT_CACHE_READY_TEMPLATE.override(
                directory + "/{device_uuid}.ready"
            )
        )

    @contextmanager
    def _daemon(self):
        launcher = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.srt.weight_cache.daemon",
                "--model-path",
                self.model,
                "--timeout",
                str(self.timeout),
                *self.parallel_args,
                *self.daemon_args,
            ]
        )
        try:
            deadline = time.monotonic() + self.timeout
            for device in self.devices:
                ready = Path(get_ready_path(device))
                while not ready.exists() or not ready.stat().st_size:
                    self.assertIsNone(launcher.poll(), "Daemon exited before readiness")
                    if time.monotonic() >= deadline:
                        self.fail(f"Timed out waiting for {ready}")
                    time.sleep(1)
            replies = [_query_daemon(device) for device in self.devices]
            for reply in replies:
                self.assertEqual(reply["status"], "ok")
            yield launcher, replies
        finally:
            if launcher.poll() is None:
                kill_process_tree(launcher.pid)

    @contextmanager
    def _server(self, url, *, mode="client"):
        logs = io.StringIO()
        process = popen_launch_server(
            self.model,
            url,
            timeout=self.timeout,
            other_args=[
                *self.parallel_args,
                "--weight-cache-mode",
                mode,
                *self.server_args,
            ],
            return_stdout_stderr=(logs, logs),
        )
        try:
            yield process, logs
        finally:
            if process.poll() is None:
                terminate_and_kill_process_tree(process)

    def _generate(self, url):
        # Repeat the full prefill after an owner exits, even for identical prompts.
        requests.post(f"{url}/flush_cache?timeout=15", timeout=30).raise_for_status()
        outputs = []
        for prompt in PROMPTS:
            response = requests.post(
                f"{url}/generate",
                json={
                    "text": prompt,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 32,
                        "ignore_eos": True,
                    },
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            tokens = response.json()["output_ids"]
            self.assertEqual(len(tokens), 32)
            outputs.append(tokens)
        return outputs

    def _publication(self, replies):
        versions = set()
        for reply in replies:
            self.assertTrue(reply["snapshot"])
            self.assertTrue(reply["manifest"])
            self.assertTrue(reply["publication_id"])
            versions.add(reply["publication_id"])
        self.assertEqual(len(versions), 1)
        return versions.pop()

    def _assert_snapshot(self, logs, version):
        self.assertEqual(logs.count("vmm_fd: mapped"), self.tp_size)
        self.assertEqual(
            logs.count(f"Loaded model via IPC using VMM snapshot {version}"),
            self.tp_size,
            "Every rank must validate the same committed snapshot.",
        )


class TestWeightCacheDaemonTP1SmokeVmmFd(_WeightCacheTest):
    # ModelConfig writes this into the HF config hashed by both processes.
    daemon_args: ClassVar[list[str]] = ["--context-length", "4096"]
    server_args = daemon_args.copy()

    def test_matches_disk_and_survives_daemon_exit(self):
        url = DEFAULT_URL_FOR_TEST
        with self._server(url, mode="off"):
            reference = self._generate(url)

        with self._daemon() as (launcher, replies):
            version = self._publication(replies)
            with self._server(url) as (_, logs):
                self.assertEqual(self._generate(url), reference)
                self._assert_snapshot(logs.getvalue(), version)
                self.assertIsNone(launcher.poll())
                self.assertNotIn("serving continues", logs.getvalue())
                launcher.send_signal(signal.SIGINT)
                self.assertEqual(launcher.wait(timeout=60), 0)
                deadline = time.monotonic() + 60
                while logs.getvalue().count("serving continues") < self.tp_size:
                    if time.monotonic() >= deadline:
                        self.fail("Not all clients observed daemon exit")
                    time.sleep(1)
                self.assertEqual(self._generate(url), reference)


class TestWeightCacheDaemonTP2VmmFd(TestWeightCacheDaemonTP1SmokeVmmFd):
    tp_size = 2
    daemon_args: ClassVar[list[str]] = ["--weight-cache-transport", "vmm_fd"]
    server_args = daemon_args.copy()


class TestWeightCacheDaemonRawFallback(_WeightCacheTest):
    daemon_args: ClassVar[list[str]] = [
        "--weight-cache-transport",
        "torch_ipc",
        "--load-format",
        "safetensors",
    ]
    server_args = daemon_args.copy()

    def test_empty_daemon_loads_checkpoint(self):
        with self._daemon() as (launcher, replies):
            for reply in replies:
                self.assertFalse(reply["snapshot"])
                self.assertIsNone(reply["publication_id"])
                self.assertIsNone(reply["config"])
                self.assertNotIn("manifest", reply)
            with self._server(DEFAULT_URL_FOR_TEST) as (_, logs):
                self._generate(DEFAULT_URL_FOR_TEST)
                self.assertNotIn("vmm_fd: mapped", logs.getvalue())
                self.assertNotIn("Loaded model via IPC", logs.getvalue())
                self.assertIsNone(launcher.poll())


class TestWeightCacheDaemonQwen3MoeEP(TestWeightCacheDaemonRawFallback):
    model_override = DEFAULT_TARGET_MODEL_EAGLE_DP_ATTN
    tp_size = 2
    daemon_args: ClassVar[list[str]] = ["--ep-size", "2", "--random-seed", "42"]
    server_args = daemon_args.copy()


@unittest.skipIf(
    torch.cuda.device_count() < 2, "Keep the three launches on the 2-GPU runner"
)
class TestWeightCacheDaemonVmmFdTwoClients(_WeightCacheTest):
    expect_server_exit = True
    server_args: ClassVar[list[str]] = ["--max-total-tokens", "16384"]

    def test_two_clients_one_exits(self):
        port = find_available_port(int(DEFAULT_URL_FOR_TEST.rsplit(":", 1)[1]))
        other_url = f"http://127.0.0.1:{port}"
        with self._daemon() as (_, replies):
            version = self._publication(replies)
            owner = psutil.Process(replies[0]["pid"])
            with (
                self._server(DEFAULT_URL_FOR_TEST) as (a, a_logs),
                self._server(other_url) as (b, b_logs),
            ):
                reference = self._generate(DEFAULT_URL_FOR_TEST)
                self.assertEqual(self._generate(other_url), reference)
                self._assert_snapshot(a_logs.getvalue(), version)
                self._assert_snapshot(b_logs.getvalue(), version)
                fds = owner.num_fds()

                self.assertIsNone(a.poll())
                terminate_and_kill_process_tree(a)
                self.assertEqual(self._generate(other_url), reference)
                self.assertEqual(owner.num_fds(), fds)

                with self._server(DEFAULT_URL_FOR_TEST) as (_, c_logs):
                    self.assertEqual(self._generate(DEFAULT_URL_FOR_TEST), reference)
                    self._assert_snapshot(c_logs.getvalue(), version)
                    self.assertIsNone(b.poll())
                    kill_process_tree(b.pid)
                    self.assertEqual(self._generate(DEFAULT_URL_FOR_TEST), reference)
                    self.assertEqual(owner.num_fds(), fds)


if __name__ == "__main__":
    unittest.main()
