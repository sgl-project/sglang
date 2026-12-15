# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Single-GPU barrier test for initialized engine snapshots (no CRIU required).

Exercises the real engine startup entry, loopback distributed-init pinning,
`_run_canary`, memory release/reload rehearsal, release-time port override,
RNG reseeding, and post-barrier serving on a live CUDA scheduler.
"""

import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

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

register_cuda_ci(est_time=90, stage="base-b", runner_config="1-gpu-small")

_LOOPBACK_IPS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
_LOOPBACK_OR_WILDCARD_IPS = _LOOPBACK_IPS | frozenset({"0.0.0.0", "::"})


def _local_model_dir(model_name: str) -> str:
    if os.path.isdir(model_name):
        return model_name
    return snapshot_download(model_name)


def _tree_tcp_connections(root_pid: int):
    proc = psutil.Process(root_pid)
    procs = [proc, *proc.children(recursive=True)]
    listening = []
    established = []
    for member in procs:
        try:
            getter = getattr(member, "net_connections", member.connections)
            conns = getter(kind="tcp")
        except psutil.Error:
            continue
        for conn in conns:
            if conn.status == psutil.CONN_LISTEN and conn.laddr:
                listening.append((conn.laddr.ip, conn.laddr.port))
            elif conn.status == psutil.CONN_ESTABLISHED and conn.laddr and conn.raddr:
                established.append(
                    (conn.laddr.ip, conn.laddr.port, conn.raddr.ip, conn.raddr.port)
                )
    return listening, established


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
    control_dir: Path,
    proc: subprocess.Popen,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://{host}:{port}/health"
    while time.monotonic() < deadline:
        if error := control.read_error(control_dir):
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


def _stub_manifest(
    artifact_path: Path,
    model_path: str,
    host: str,
    port: int,
    dist_port: int,
    root_pid: int,
    scheduler_info: control.SchedulerInfo,
) -> SnapshotManifest:
    return SnapshotManifest(
        format=MANIFEST_FORMAT,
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
            kernel="0",
            libc=["glibc", "0"],
            torch="0",
            cuda_runtime="0",
            sglang_kernel="0",
            transformers="0",
            triton="0",
            criu="0",
            cuda_checkpoint="0",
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
        http_port = runtime.allocate_dist_port()
        dist_port = runtime.allocate_dist_port(exclude={http_port})
        override_port = runtime.allocate_dist_port(exclude={http_port, dist_port})

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "artifact"
            artifact_path.mkdir(mode=0o700)
            for subdir in ("control", "runtime/cache", "runtime/tmp"):
                (artifact_path / subdir).mkdir(parents=True, exist_ok=True)
            control_dir = artifact_path / control.CONTROL_DIRNAME

            env = controller._child_environment(os.environ, artifact_path, dist_port)
            env["SGLANG_ENABLE_RUNNING_REQS_CHECK"] = "1"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "sglang.srt.engine_snapshot.startup",
                    "--model-path",
                    model_dir,
                    "--enable-memory-saver",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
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
                self.assertGreaterEqual(scheduler_info.canary.token_id, 0)
                self.assertTrue(math.isfinite(scheduler_info.canary.logprob))
                self.assertEqual(engine_info.model_path, model_dir)
                self.assertEqual(engine_info.host, "0.0.0.0")
                self.assertEqual(engine_info.port, http_port)

                # Before release: HTTP must not be bound, TCPStore must listen on
                # dist_port (wildcard/loopback, never a specific container IP),
                # and established TCP connections must stay on loopback.
                listening, established = _tree_tcp_connections(proc.pid)
                listening_ports = {port for _ip, port in listening}
                self.assertIn(dist_port, listening_ports)
                self.assertNotIn(http_port, listening_ports)
                for ip, _port in listening:
                    self.assertIn(ip, _LOOPBACK_OR_WILDCARD_IPS)
                for lip, _lport, rip, _rport in established:
                    self.assertIn(lip, _LOOPBACK_IPS)
                    self.assertIn(rip, _LOOPBACK_IPS)

                publish_manifest(
                    artifact_path,
                    _stub_manifest(
                        artifact_path,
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
                    control_dir,
                    proc,
                    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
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

                resp = requests.post(
                    f"http://127.0.0.1:{override_port}/generate",
                    json={
                        "text": startup.CANARY_PROMPT,
                        "sampling_params": {
                            "temperature": 0.0,
                            "max_new_tokens": 1,
                        },
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                body = resp.json()
                self.assertEqual(body["output_ids"], [scheduler_info.canary.token_id])
            finally:
                terminate_and_kill_process_tree(proc)


if __name__ == "__main__":
    unittest.main()
