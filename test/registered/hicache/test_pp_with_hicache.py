"""
Usage:
python3 -m unittest test_pp_with_hicache.TestPPWithHiCache.test_eval_accuracy
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=143, stage="extra-b", runner_config="4-gpu-h100")

import os
import socket
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace
from urllib.parse import urlparse

import requests

from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)


class TestPPWithHiCache(CustomTestCase):
    process = None
    _mooncake_metadata_process = None
    _mooncake_master_process = None

    @classmethod
    def setUpClass(cls):
        cls.base_url = f"http://127.0.0.1:{find_available_port(23337)}"
        parsed_url = urlparse(cls.base_url)
        cls.base_host = parsed_url.hostname
        cls.base_port = str(parsed_url.port)
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST

        cls._start_mooncake_services()

        server_args_dict = {
            "--enable-hierarchical-cache": True,
            "--mem-fraction-static": 0.6,
            "--hicache-ratio": 1.2,
            "--page-size": 64,
            "--enable-cache-report": True,
            "--hicache-storage-prefetch-policy": "wait_complete",
            "--hicache-storage-backend": "mooncake",
            "--tp-size": 2,
            "--pp-size": 2,
            "--chunked-prefill-size": 256,
            "--hicache-mem-layout": "page_first",
        }

        final_server_args = []
        for key, value in server_args_dict.items():
            final_server_args.append(str(key))
            if value is not True:
                final_server_args.append(str(value))

        env_vars = {
            **os.environ,
            **cls._mooncake_env(),
            "SGLANG_ENABLE_RANK_CONSENSUS_CHECKER": "1",
        }

        try:
            cls.process = popen_launch_server(
                cls.model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=final_server_args,
                env=env_vars,
            )
        except Exception:
            cls._stop_mooncake_services()
            raise

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        cls._stop_mooncake_services()

    @classmethod
    def _start_mooncake_services(cls):
        try:
            import mooncake.http_metadata_server  # type: ignore  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(
                f"Mooncake metadata server module unavailable: {exc}"
            ) from exc

        cls._mooncake_master_port = find_available_port(50051)
        cls._mooncake_metadata_port = find_available_port(8080)
        cls._mooncake_metrics_port = find_available_port(10000)

        try:
            cls._mooncake_metadata_process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "mooncake.http_metadata_server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(cls._mooncake_metadata_port),
                ],
                preexec_fn=os.setsid,
            )
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            cls._stop_mooncake_services()
            raise unittest.SkipTest(
                f"Could not start Mooncake metadata service: {exc}"
            ) from exc

        try:
            cls._mooncake_master_process = subprocess.Popen(
                [
                    "mooncake_master",
                    "--port",
                    str(cls._mooncake_master_port),
                    "--metrics_port",
                    str(cls._mooncake_metrics_port),
                ],
                preexec_fn=os.setsid,
            )
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            cls._stop_mooncake_services()
            raise unittest.SkipTest(f"Could not start mooncake_master: {exc}") from exc

        if not cls._wait_for_mooncake_ready():
            cls._stop_mooncake_services()
            raise RuntimeError("Mooncake services did not become ready in time")

    @classmethod
    def _stop_mooncake_services(cls):
        for proc in (cls._mooncake_metadata_process, cls._mooncake_master_process):
            if proc is not None:
                terminate_and_kill_process_tree(proc)
        cls._mooncake_metadata_process = None
        cls._mooncake_master_process = None

    @classmethod
    def _mooncake_env(cls):
        return {
            "MOONCAKE_MASTER": f"127.0.0.1:{cls._mooncake_master_port}",
            "MOONCAKE_PROTOCOL": "tcp",
            "MC_MS_AUTO_DISC": "0",
            "MOONCAKE_DEVICE": "",
            "MOONCAKE_TE_META_DATA_SERVER": f"http://127.0.0.1:{cls._mooncake_metadata_port}/metadata",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": "4294967296",
            "SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1",
        }

    @classmethod
    def _wait_for_mooncake_ready(cls, timeout: int = 30) -> bool:
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{cls._mooncake_metadata_port}/metadata"
        params = {"key": "sglang-readiness"}
        payload = b"ready"
        while time.monotonic() < deadline:
            if any(
                proc.poll() is not None
                for proc in (
                    cls._mooncake_metadata_process,
                    cls._mooncake_master_process,
                )
            ):
                return False
            try:
                # A live process or an HTTP 404 does not prove the metadata route works.
                requests.put(
                    url, params=params, data=payload, timeout=2
                ).raise_for_status()
                response = requests.get(url, params=params, timeout=2)
                response.raise_for_status()
                if response.content != payload:
                    return False
                requests.delete(url, params=params, timeout=2).raise_for_status()
                with socket.create_connection(
                    ("127.0.0.1", cls._mooncake_master_port), timeout=2
                ):
                    return True
            except (requests.RequestException, OSError):
                time.sleep(0.5)
        return False

    def flush_cache(self):
        res = requests.post(
            f"{self.base_url}/flush_cache",
            params={"timeout": 30},
            timeout=40,
        )
        res.raise_for_status()

    def test_eval_accuracy(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            api="completion",
            max_tokens=512,
            num_examples=40,
            num_threads=24,
        )

        metrics_initial = run_eval(args)
        self.assertGreater(metrics_initial["score"], 0.6)

        self.flush_cache()

        metrics_cached = run_eval(args)
        self.assertGreater(metrics_cached["score"], 0.6)

        accuracy_diff = abs(metrics_initial["score"] - metrics_cached["score"])
        self.assertLess(accuracy_diff, 0.05)


if __name__ == "__main__":
    unittest.main()
