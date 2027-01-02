# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Single-GPU barrier test for initialized engine snapshots (no CRIU required).

Exercises the real engine startup entry with default CUDA graphs enabled,
loopback distributed-init pinning, TCP socket hygiene at the barrier,
`_run_canary`, memory release/reload rehearsal, release-time port override,
RNG reseeding, and multi-token greedy decode parity before and after release.
"""

import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional

import psutil
import requests
from huggingface_hub import snapshot_download

from sglang.srt.engine_snapshot import control, controller, startup
from sglang.srt.engine_snapshot.manifest import (
    MANIFEST_FORMAT,
    SnapshotIdentity,
    SnapshotManifest,
    SnapshotModelFile,
    created_at_now,
    new_snapshot_id,
    publish_manifest,
)
from sglang.srt.engine_snapshot.runtime import SnapshotRuntime
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-small")

_GREEDY_COMPARE_TOKENS = 16


def _local_model_dir(model_name: str) -> str:
    if os.path.isdir(model_name):
        return model_name
    return snapshot_download(model_name)


def _wait_for_path(
    path: Path,
    control_dir: Path,
    proc: subprocess.Popen,
    timeout: float,
    description: str,
) -> None:
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if error := control.read_error(control_dir):
            raise AssertionError(f"Engine failed before {description}: {error}")
        if proc.poll() is not None:
            raise AssertionError(
                f"Engine exited ({proc.returncode}) before {description}"
            )
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {description}")
        time.sleep(0.1)


def _wait_for_health(
    host: str,
    port: int,
    proc: subprocess.Popen,
    timeout: float,
    control_dir: Optional[Path] = None,
) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://{host}:{port}/health"
    while time.monotonic() < deadline:
        if control_dir is not None and (error := control.read_error(control_dir)):
            raise AssertionError(f"Engine failed before /health: {error}")
        if proc.poll() is not None:
            raise AssertionError(f"Engine exited ({proc.returncode}) before /health")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise AssertionError(f"Timed out waiting for {url}")


def _generate_greedy_tokens(
    host: str, port: int, prompt: str, max_new_tokens: int
) -> list[int]:
    resp = requests.post(
        f"http://{host}:{port}/generate",
        json={
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
            },
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["output_ids"]


def _stub_manifest(
    artifact_path: Path,
    snapshot_id: str,
    model_path: str,
    host: str,
    port: int,
    dist_port: int,
    root_pid: int,
    scheduler_info: control.SchedulerInfo,
) -> SnapshotManifest:
    return SnapshotManifest(
        format=MANIFEST_FORMAT,
        snapshot_id=snapshot_id,
        artifact_path=str(artifact_path),
        created_at=created_at_now(),
        artifact_bytes=1,
        model_path=model_path,
        host=host,
        port=port,
        dist_port=dist_port,
        identity=SnapshotIdentity(
            sglang_code="test",
            model=[SnapshotModelFile("config.json", 1, 1)],
            host_id="test",
            gpu_name="NVIDIA GPU",
            gpu_uuid=scheduler_info.gpu_uuid,
            driver_version="0",
            python="3",
            kernel="linux",
            libc=["glibc", "0"],
            torch="0",
            cuda_runtime="0",
            sglang_kernel="0",
            transformers="0",
            triton="0",
            criu="0",
            cuda_plugin="0",
            environment=[],
        ),
        root_pid=root_pid,
        pids=[root_pid],
        cuda_pids=[root_pid],
        stdio=["pipe:[1]", "pipe:[2]"],
        files=[],
        dev_shm=[],
        canary=scheduler_info.canary,
    )


class TestEngineSnapshotCanary(CustomTestCase):
    def test_snapshot_barrier_canary_reload_and_serving(self):
        model_dir = _local_model_dir(DEFAULT_SMALL_MODEL_NAME_FOR_TEST)
        runtime = SnapshotRuntime()
        baseline_port = runtime.allocate_dist_port()
        http_port = runtime.allocate_dist_port(exclude={baseline_port})
        dist_port = runtime.allocate_dist_port(exclude={baseline_port, http_port})
        override_port = runtime.allocate_dist_port(
            exclude={baseline_port, http_port, dist_port}
        )

        # Capture a pre-release greedy decode reference with the default CUDA
        # graph configuration so post-release decode parity is checked directly.
        baseline_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                model_dir,
                "--mem-fraction-static",
                "0.7",
                "--host",
                "127.0.0.1",
                "--port",
                str(baseline_port),
            ],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            _wait_for_health(
                "127.0.0.1",
                baseline_port,
                baseline_proc,
                DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            )
            baseline_tokens = _generate_greedy_tokens(
                "127.0.0.1",
                baseline_port,
                startup.CANARY_PROMPT,
                _GREEDY_COMPARE_TOKENS,
            )
            self.assertGreater(len(baseline_tokens), 1)
        finally:
            terminate_and_kill_process_tree(baseline_proc)
            baseline_proc.wait(timeout=30)

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "artifact"
            artifact_path.mkdir(mode=0o700)
            for subdir in ("control", "runtime/cache", "runtime/tmp"):
                (artifact_path / subdir).mkdir(parents=True, exist_ok=True)
            control_dir = artifact_path / control.CONTROL_DIRNAME
            snapshot_id = new_snapshot_id()

            env = controller._child_environment(
                os.environ, artifact_path, dist_port, snapshot_id
            )
            env["SGLANG_ENABLE_RUNNING_REQS_CHECK"] = "1"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "sglang.srt.engine_snapshot.startup",
                    "--model-path",
                    model_dir,
                    "--enable-memory-saver",
                    "--mem-fraction-static",
                    "0.7",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(http_port),
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                _wait_for_path(
                    control_dir / control.READY,
                    control_dir,
                    proc,
                    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    "ready.json",
                )
                scheduler_info = control.read_json(
                    control_dir, control.SCHEDULER, control.SchedulerInfo
                )
                engine_info = control.read_json(
                    control_dir, control.READY, control.EngineInfo
                )

                self.assertEqual(scheduler_info.canary.prompt, startup.CANARY_PROMPT)
                self.assertEqual(scheduler_info.canary.token_id, baseline_tokens[0])
                self.assertTrue(math.isfinite(scheduler_info.canary.logprob))
                self.assertEqual(engine_info.model_path, model_dir)
                self.assertEqual(engine_info.host, "0.0.0.0")
                self.assertEqual(engine_info.port, http_port)

                # Before release: HTTP must not be bound, and the tree must pass
                # the runtime's TCP socket hygiene check without relying on
                # nvidia-smi PID visibility inside isolated CI containers.
                pids = runtime.tree_pids(proc.pid)
                scheduler_pids = [
                    child.pid
                    for child in psutil.Process(proc.pid).children(recursive=True)
                    if "sglang::scheduler" in " ".join(child.cmdline())
                ]
                self.assertTrue(scheduler_pids, f"no scheduler child in {pids}")
                self.assertEqual(
                    runtime.unexpected_tcp_sockets(
                        proc.pid, pids, scheduler_pids, dist_port
                    ),
                    [],
                )

                publish_manifest(
                    artifact_path,
                    _stub_manifest(
                        artifact_path,
                        snapshot_id,
                        model_dir,
                        engine_info.host,
                        engine_info.port,
                        dist_port,
                        proc.pid,
                        scheduler_info,
                    ),
                )
                control.write_release(control_dir, port=override_port)

                _wait_for_path(
                    control_dir / control.RESUMED,
                    control_dir,
                    proc,
                    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    "resumed.json",
                )
                resumed = control.read_json(
                    control_dir, control.RESUMED, control.ResumedInfo
                )
                self.assertTrue(
                    scheduler_info.canary.matches(resumed.token_id, resumed.logprob)
                )

                _wait_for_health(
                    "127.0.0.1",
                    override_port,
                    proc,
                    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    control_dir=control_dir,
                )

                # Omitting --random-seed must reseed the scheduler on release.
                info = requests.get(
                    f"http://127.0.0.1:{override_port}/server_info", timeout=30
                )
                info.raise_for_status()
                server_info = info.json()
                self.assertNotEqual(
                    server_info["internal_states"][0]["random_seed"],
                    server_info["random_seed"],
                )

                # Multi-token greedy decode exercises the captured decode CUDA
                # graphs after memory release and weight reload.
                restored_tokens = _generate_greedy_tokens(
                    "127.0.0.1",
                    override_port,
                    startup.CANARY_PROMPT,
                    _GREEDY_COMPARE_TOKENS,
                )
                self.assertEqual(restored_tokens, baseline_tokens)
            finally:
                terminate_and_kill_process_tree(proc)
                proc.wait(timeout=30)


if __name__ == "__main__":
    unittest.main()
