# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from recipe_publish import validate  # noqa: E402
from recipe_report import main as report_recipe  # noqa: E402
from recipe_retention import retain  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POD_SCRIPT = REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh"
CLUSTER_SCRIPT = REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh"


def _write_exec(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o700)


def _init_git_repo(repo_dir: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=env, check=True, timeout=10)
    (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README.md"], cwd=repo_dir, env=env, check=True, timeout=10
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=repo_dir,
        env=env,
        check=True,
        timeout=10,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, timeout=10
    ).strip()


def _install_shims(bin_dir: Path) -> None:
    stat_shim = """#!{py}
import os, stat, sys
args = [a for a in sys.argv[1:] if a != "--"]
fmt = None
paths = []
i = 0
while i < len(args):
    if args[i] == "-c" and i + 1 < len(args):
        fmt = args[i + 1]
        i += 2
    else:
        paths.append(args[i])
        i += 1
target = paths[0]
st = os.lstat(target)
if fmt == "%a":
    print(f"{{stat.S_IMODE(st.st_mode):o}}")
elif fmt == "%u":
    fake_uid = os.environ.get("SHIM_ARTIFACT_OWNER_UID")
    if fake_uid and os.path.realpath(target) == os.path.realpath(os.environ["SHIM_ARTIFACT_ROOT"]):
        print(fake_uid)
    else:
        print(st.st_uid)
else:
    raise SystemExit(2)
""".format(py=sys.executable)
    chown_shim = """#!{py}
import os, sys
check_file = os.environ.get("SHIM_CHOWN_CHECK_PIDS_FILE")
live_out = os.environ.get("SHIM_CHOWN_LIVE_OUT")
if check_file and live_out and os.path.exists(check_file):
    live = []
    with open(check_file, encoding="utf-8") as cf:
        for tok in cf.read().split():
            pid = int(tok)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            except OSError:
                live.append(str(pid))
            else:
                live.append(str(pid))
    with open(live_out, "a", encoding="utf-8") as lf:
        lf.write(" ".join(live) + "\\n")
with open(os.environ["SHIM_CHOWN_LOG"], "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
""".format(py=sys.executable)
    _write_exec(bin_dir / "stat", stat_shim)
    _write_exec(bin_dir / "chown", chown_shim)
    py_link = bin_dir / "python3"
    if not py_link.exists():
        py_link.symlink_to(sys.executable)


def _wait_for_file(path: Path, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


def _wait_pid_dead(pid: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} still alive after {timeout_s}s")


def _restore_tree_perms(root: Path) -> None:
    if not root.exists():
        return
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        for name in dirnames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                try:
                    os.chmod(p, 0o700)
                except OSError:
                    pass
        for name in filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass


class PodSignalAndRetentionTest(unittest.TestCase):
    def _prepare_pod_sandbox(
        self,
        root: Path,
        container_script: str,
        *,
        nnodes: int = 1,
        grace_s: int = 2,
    ) -> tuple[Path, Path, Path, dict[str, str]]:
        workspace = root / "workspace"
        workspace.mkdir()
        sha = _init_git_repo(workspace)
        scripts_dir = workspace / "scripts/ci/ppu"
        scripts_dir.mkdir(parents=True)
        (workspace / "test/ppu/policy/models").mkdir(parents=True)
        (workspace / "test/ppu/policy/models/glm-5.3.yaml").write_text(
            "model: glm-5.3\n", encoding="utf-8"
        )
        _write_exec(
            scripts_dir / "recipe_bundle.py",
            f"import sys\nif sys.argv[1] == 'checkout-digest':\n    print('{'a' * 64}')\n",
        )
        _write_exec(scripts_dir / "recipe_container.sh", container_script)
        if nnodes > 1:
            _write_exec(
                scripts_dir / "recipe_multinode_rendezvous.sh",
                "#!/usr/bin/env bash\nprintf '127.0.0.1:29500\\n'\n",
            )
            _write_exec(
                scripts_dir / "recipe_multinode_gid_index.sh",
                "#!/usr/bin/env bash\nprintf '3\\n'\n",
            )
            _write_exec(
                scripts_dir / "recipe_multinode_gloo_iface.sh",
                "#!/usr/bin/env bash\nprintf 'eth0\\n'\n",
            )
        hf_cache = root / "hf"
        (hf_cache / "hub").mkdir(parents=True)
        jit_dir = root / "jit"
        jit_dir.mkdir()
        artifacts = root / "artifacts"
        artifacts.mkdir(mode=0o700)
        artifacts.chmod(0o700)
        bin_dir = root / "bin"
        _install_shims(bin_dir)
        chown_log = root / "chown.log"

        pod_copy = root / "run_recipe_pod_test.sh"
        pod_text = (
            POD_SCRIPT.read_text(encoding="utf-8")
            .replace("/workspace/source", str(workspace))
            .replace("/recipe-jit", str(jit_dir))
        )
        _write_exec(pod_copy, pod_text)

        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TIER": "fast_sanity",
            "MODEL_KEY": "glm-5.3",
            "RECIPE_PPU_COUNT": "8",
            "RECIPE_NNODES": str(nnodes),
            "NODE_RANK": "0",
            "PPU_CI_SOURCE_SHA": sha,
            "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            "PPU_CI_RECIPE_TREE_SHA256": "a" * 64,
            "PPU_CI_RECIPE_IMAGE_KEY": "b" * 64,
            "PPU_CI_HF_CACHE_ROOT": str(hf_cache),
            "PPU_CI_WORKER_ARTIFACT_DIR": str(artifacts),
            "PPU_CI_POD_STOP_GRACE_SECONDS": str(grace_s),
            "SHIM_ARTIFACT_ROOT": str(artifacts),
            "SHIM_ARTIFACT_OWNER_UID": str(os.getuid() + 1000),
            "SHIM_CHOWN_LOG": str(chown_log),
        }
        return pod_copy, artifacts, chown_log, env

    def test_sigterm_stops_server_session_and_runs_finish_chown(self):
        for nnodes in (1, 2):
            with (
                self.subTest(nnodes=nnodes),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                server_pid_file = root / "server.pid"
                stub_server = root / "stub_server.py"
                stub_server.write_text(
                    "import os, pathlib, signal, sys, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
                    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                container_sh = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    f"exec {sys.executable} -B - <<'PY'\n"
                    "import sys\n"
                    f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                    "import recipe_runner\n"
                    "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                    f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}], 'server_env': {{}}}}\n"
                    "with recipe_runner.server(cfg, 'fast_full', {}, 60):\n"
                    "    pass\n"
                    "PY\n"
                )
                pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                    root, container_sh, nnodes=nnodes, grace_s=3
                )
                with subprocess.Popen(
                    ["bash", str(pod_copy)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        server_pid = int(
                            _wait_for_file(server_pid_file, timeout_s=10.0)
                        )
                        start = time.monotonic()
                        proc.send_signal(signal.SIGTERM)
                        out, err = proc.communicate(timeout=5)
                        elapsed = time.monotonic() - start
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=5)

                self.assertEqual(proc.returncode, 143, out + err)
                self.assertLess(elapsed, 5.0)
                _wait_pid_dead(server_pid, timeout_s=3.0)
                chown_calls = chown_log.read_text(encoding="utf-8")
                self.assertIn(f"-Rh --reference={artifacts}", chown_calls)
                if nnodes == 2:
                    done = json.loads(
                        (artifacts / "ranks/barrier/rank0.done").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(done["status"], "error")
                    self.assertEqual(done["exit_code"], 143)
                    self.assertEqual(
                        (artifacts / "ranks/rank-0.status")
                        .read_text(encoding="utf-8")
                        .strip(),
                        "143",
                    )

    def test_sigterm_force_kills_sigign_grandchild_session_before_kubelet_sigkill(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            pids_file = root / "pids.json"
            container_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"exec {sys.executable} -B - <<'PY'\n"
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "grand = subprocess.Popen(\n"
                "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
                "    start_new_session=True,\n"
                ")\n"
                f"pathlib.Path({str(pids_file)!r}).write_text(json.dumps({{'child': os.getpid(), 'grand': grand.pid}}), encoding='utf-8')\n"
                "time.sleep(60)\n"
                "PY\n"
            )
            pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=1
            )
            pids = {}
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    pids = json.loads(_wait_for_file(pids_file, timeout_s=10.0))
                    start = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    out, err = proc.communicate(timeout=5)
                    elapsed = time.monotonic() - start
                    _wait_pid_dead(pids["child"], timeout_s=2.0)
                    _wait_pid_dead(pids["grand"], timeout_s=2.0)
                finally:
                    for p in pids.values():
                        try:
                            os.kill(p, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)

            self.assertEqual(proc.returncode, 143, out + err)
            self.assertLess(elapsed, 4.0)
            self.assertIn(
                f"-Rh --reference={artifacts}",
                chown_log.read_text(encoding="utf-8"),
            )

    def test_workload_exit_codes_propagate_and_run_finish_chown(self):
        for expected_code in (0, 7):
            with (
                self.subTest(expected_code=expected_code),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                container_sh = f"#!/usr/bin/env bash\nexit {expected_code}\n"
                pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                    root, container_sh, nnodes=1, grace_s=1
                )
                proc = subprocess.run(
                    ["bash", str(pod_copy)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(
                    proc.returncode, expected_code, proc.stdout + proc.stderr
                )
                self.assertIn(
                    f"-Rh --reference={artifacts}",
                    chown_log.read_text(encoding="utf-8"),
                )

    @unittest.skipIf(os.geteuid() == 0, "chmod 0000 is bypassed by root")
    def test_partial_retention_preserves_cpu_evidence_when_pod_files_unreadable(self):
        sha = "a" * 40
        for results_mode, sub_mode in ((0o000, 0o600), (0o700, 0o000)):
            with (
                self.subTest(results_mode=oct(results_mode), sub_mode=oct(sub_mode)),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                source = root / "scratch"
                (source / "results/evalscope/reviews").mkdir(parents=True)
                (source / "ranks/rank-1").mkdir(parents=True)
                (source / "launcher.log").write_text("timeout\n", encoding="utf-8")
                (source / "scheduler-output").write_text(
                    "job_status=timeout\n", encoding="utf-8"
                )
                (source / "recipe-phase.txt").write_text(
                    "cluster_worker\n", encoding="utf-8"
                )
                (source / "pod-status.json").write_text("{}\n", encoding="utf-8")
                (source / "provenance.json").write_text(
                    json.dumps(
                        {
                            "runtime_image": "@sha256:" + "d" * 64,
                            "recipe_tree_sha256": "c" * 64,
                        }
                    ),
                    encoding="utf-8",
                )

                # Simulate root-owned umask-077 Pod files left un-chowned after SIGKILL.
                (source / "runtime.log").write_text("pod runtime\n", encoding="utf-8")
                (source / "worker-phase.txt").write_text(
                    "server_startup\n", encoding="utf-8"
                )
                (source / "runtime-versions.json").write_text(
                    '{"sglang":"0.5.23"}\n', encoding="utf-8"
                )
                (source / "results/summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                (source / "results/sglang_serve_fast_full.log").write_text(
                    "serve\n", encoding="utf-8"
                )
                (source / "results/evalscope/reviews/out.json").write_text(
                    "{}\n", encoding="utf-8"
                )
                (source / "ranks/rank-1/runtime.log").write_text(
                    "rank1\n", encoding="utf-8"
                )

                try:
                    for p in (
                        source / "runtime.log",
                        source / "worker-phase.txt",
                        source / "runtime-versions.json",
                        source / "results/summary.json",
                        source / "results/sglang_serve_fast_full.log",
                    ):
                        p.chmod(sub_mode if p.parent.name == "results" else 0o000)
                    (source / "results/evalscope").chmod(sub_mode)
                    (source / "results").chmod(results_mode)
                    (source / "ranks").chmod(0o000)

                    report_path = root / "public.json"
                    env = {
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "999",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": "failure",
                    }
                    with (
                        patch.dict(os.environ, env),
                        patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                    ):
                        rc = report_recipe()
                    self.assertEqual(rc, 1)
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    validate(result)
                    self.assertEqual(result["outcome"], "fail")
                    self.assertIs(result["private_retention"], True)
                    self.assertEqual(result["failure_phase"], "cluster_worker")
                    self.assertEqual(result["runtime_image"], "@sha256:" + "d" * 64)
                    self.assertEqual(result["recipe_tree_sha256"], "c" * 64)

                    dest = (
                        archive
                        / "sglang/logs/sglang-for-sail/999-1"
                        / sha[:12]
                        / "fast_sanity/glm-5.3"
                    )
                    self.assertTrue((dest / "index.json").is_file())
                    index = json.loads(
                        (dest / "index.json").read_text(encoding="utf-8")
                    )
                    for kept in (
                        "launcher.log",
                        "scheduler-output",
                        "recipe-phase.txt",
                        "pod-status.json",
                        "provenance.json",
                    ):
                        self.assertIn(kept, index["files"])
                        self.assertTrue((dest / kept).is_file())
                    self.assertNotIn("runtime.log", index["files"])
                    self.assertNotIn("summary.json", index["files"])
                finally:
                    _restore_tree_perms(source)

    @unittest.skipIf(os.geteuid() == 0, "chmod 0000 is bypassed by root")
    def test_retention_remains_fail_closed_for_success_required_files_and_symlinks(
        self,
    ):
        sha = "a" * 40
        # 1) success outcome with unreadable optional or required file must fail closed
        for bad_rel in ("runtime.log", "results/summary.json"):
            with (
                self.subTest(case="success_unreadable", bad_rel=bad_rel),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                source = root / "scratch"
                (source / "results").mkdir(parents=True)
                (source / "launcher.log").write_text("ok\n", encoding="utf-8")
                (source / "provenance.json").write_text(
                    json.dumps(
                        {
                            "runtime_image": "@sha256:" + "d" * 64,
                            "recipe_tree_sha256": "c" * 64,
                        }
                    ),
                    encoding="utf-8",
                )
                (source / "runtime.log").write_text("rt\n", encoding="utf-8")
                (source / "results/summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                try:
                    (source / bad_rel).chmod(0o000)
                    env = {
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "1001",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": "success",
                    }
                    with self.assertRaises(PermissionError):
                        retain(env)
                    report_path = root / "public.json"
                    with (
                        patch.dict(os.environ, env),
                        patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                    ):
                        self.assertEqual(report_recipe(), 1)
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    validate(result)
                    self.assertEqual(result["outcome"], "fail")
                    self.assertIs(result["private_retention"], False)
                    self.assertEqual(result["failure_phase"], "private_retention")
                finally:
                    _restore_tree_perms(source)

        # 2) partial failure with unreadable required launcher.log must fail closed
        with (
            self.subTest(case="partial_unreadable_launcher"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            source = root / "scratch"
            source.mkdir(parents=True)
            (source / "launcher.log").write_text("x\n", encoding="utf-8")
            try:
                (source / "launcher.log").chmod(0o000)
                env = {
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "glm-5.3",
                    "PPU_CI_SOURCE_SHA": sha,
                    "GITHUB_RUN_ID": "1002",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": "failure",
                }
                with self.assertRaises(PermissionError):
                    retain(env)
            finally:
                _restore_tree_perms(source)

        # 3) partial failure with symlinked file or results dir must still raise ValueError
        for kind in ("file_symlink", "dir_symlink"):
            with (
                self.subTest(case=kind),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                outside = root / "outside"
                outside.mkdir()
                (outside / "secret.txt").write_text("SECRET\n", encoding="utf-8")
                (outside / "summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                source = root / "scratch"
                source.mkdir(parents=True)
                (source / "launcher.log").write_text("ok\n", encoding="utf-8")
                if kind == "file_symlink":
                    (source / "results").mkdir()
                    (source / "runtime.log").symlink_to(outside / "secret.txt")
                else:
                    (source / "results").symlink_to(outside)
                env = {
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "glm-5.3",
                    "PPU_CI_SOURCE_SHA": sha,
                    "GITHUB_RUN_ID": "1003",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": "failure",
                }
                with self.assertRaises(ValueError):
                    retain(env)
                dest = (
                    archive
                    / "sglang/logs/sglang-for-sail/1003-1"
                    / sha[:12]
                    / "fast_sanity/glm-5.3"
                )
                self.assertFalse(dest.exists())

    def test_signal_reaps_quick_exit_wrapper_runner_and_server_before_finish(self):
        cases = [
            ("sigterm_ignore_term", signal.SIGTERM, 143, True),
            ("sigint_graceful_flush", signal.SIGINT, 130, False),
        ]
        for label, sig, expected_rc, ignore_sigterm in cases:
            with (
                self.subTest(case=label),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                server_pid_file = root / "server.pid"
                runner_pid_file = root / "runner.pid"
                check_pids_file = root / "check.pids"
                live_out_file = root / "chown-live.pids"
                stub_server = root / "stub_server.py"
                stub_server.write_text(
                    "import os, pathlib, signal, sys, time\n"
                    f"if {ignore_sigterm!r}:\n"
                    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "else:\n"
                    "    def _flush(_signum, _frame):\n"
                    "        time.sleep(0.2)\n"
                    "        raise SystemExit(0)\n"
                    "    signal.signal(signal.SIGTERM, _flush)\n"
                    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                # Mirror recipe_container.sh: EXIT trap + non-exec python3 launcher
                # so container bash exits quickly when signaled while runner/server run.
                container_sh = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "cleanup() { :; }\n"
                    "trap cleanup EXIT\n"
                    f"{sys.executable} -B - <<'PY'\n"
                    "import os, pathlib, sys\n"
                    f"pathlib.Path({str(runner_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                    f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                    "import recipe_runner\n"
                    "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                    f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}], 'server_env': {{}}}}\n"
                    "with recipe_runner.server(cfg, 'fast_full', {}, 60):\n"
                    "    pass\n"
                    "PY\n"
                )
                pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                    root, container_sh, nnodes=1, grace_s=1
                )
                env["SHIM_CHOWN_CHECK_PIDS_FILE"] = str(check_pids_file)
                env["SHIM_CHOWN_LIVE_OUT"] = str(live_out_file)
                with subprocess.Popen(
                    ["bash", str(pod_copy)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        runner_pid = int(
                            _wait_for_file(runner_pid_file, timeout_s=10.0)
                        )
                        server_pid = int(
                            _wait_for_file(server_pid_file, timeout_s=10.0)
                        )
                        check_pids_file.write_text(
                            f"{runner_pid} {server_pid}\n", encoding="utf-8"
                        )
                        time.sleep(0.2)
                        proc.send_signal(sig)
                        rc = proc.wait(timeout=8.0)
                        self.assertEqual(rc, expected_rc)
                        _wait_pid_dead(runner_pid, timeout_s=2.0)
                        _wait_pid_dead(server_pid, timeout_s=2.0)
                    finally:
                        for pid_file in (server_pid_file, runner_pid_file):
                            if pid_file.is_file():
                                try:
                                    os.kill(int(pid_file.read_text()), signal.SIGKILL)
                                except (ValueError, ProcessLookupError, OSError):
                                    pass
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=5)
                self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))
                self.assertEqual(live_out_file.read_text(encoding="utf-8").strip(), "")

    def test_direct_server_honors_grace_seconds_and_sigint(self):
        for label, sig, expected_rc in (
            ("sigterm", signal.SIGTERM, 143),
            ("sigint_from_sig_ign", signal.SIGINT, 130),
        ):
            with (
                self.subTest(case=label),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                server_pid_file = root / "server.pid"
                stub_server = root / "stub_server.py"
                stub_server.write_text(
                    "import os, pathlib, signal, sys, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                driver = root / "driver.py"
                driver.write_text(
                    "import os, signal, sys\n"
                    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                    f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                    "import recipe_runner\n"
                    "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                    f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}], 'server_env': {{}}}}\n"
                    "with recipe_runner.server(cfg, 'fast_full', {}, 60):\n"
                    "    pass\n",
                    encoding="utf-8",
                )
                artifacts = root / "artifacts"
                artifacts.mkdir(mode=0o700)
                env = {
                    **os.environ,
                    "PPU_CI_ARTIFACT_DIR": str(artifacts),
                    "PPU_CI_POD_STOP_GRACE_SECONDS": "1",
                }
                with subprocess.Popen(
                    [sys.executable, "-B", str(driver)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        server_pid = int(
                            _wait_for_file(server_pid_file, timeout_s=10.0)
                        )
                        time.sleep(0.2)
                        t0 = time.monotonic()
                        proc.send_signal(sig)
                        rc = proc.wait(timeout=3.5)
                        elapsed = time.monotonic() - t0
                        self.assertEqual(rc, expected_rc)
                        self.assertLess(elapsed, 3.5)
                        _wait_pid_dead(server_pid, timeout_s=2.0)
                    finally:
                        if server_pid_file.is_file():
                            try:
                                os.kill(
                                    int(server_pid_file.read_text()), signal.SIGKILL
                                )
                            except (ValueError, ProcessLookupError, OSError):
                                pass
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=5)

    def test_cluster_user_env_forwards_pod_stop_grace_seconds(self):
        cluster_text = CLUSTER_SCRIPT.read_text(encoding="utf-8")
        marker = "USER_ENV_JSON=$(python3"
        start = cluster_text.index(marker)
        py_start = cluster_text.index("<<'PY'\n", start) + len("<<'PY'\n")
        py_end = cluster_text.index("\nPY\n", py_start)
        py_code = cluster_text[py_start:py_end]
        base_env = {
            **os.environ,
            "PYTHONPATH": str(RUNNER_DIR),
            "TIER": "fast_sanity",
            "PPU_CI_SOURCE_SHA": "a" * 40,
            "PPU_CI_WORKER_ARTIFACT_DIR": "/tmp/worker-artifacts",
            "MODEL_KEY": "glm-5.3",
            "PPU_CI_BOARD": "M890P",
            "RECIPE_PPU_COUNT": "8",
            "RECIPE_NNODES": "1",
            "PPU_CI_RECIPE_IMAGE_KEY": "b" * 64,
            "PPU_CI_HF_CACHE_ROOT": "/cache/hf",
            "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            "PPU_CI_RECIPE_TREE_SHA256": "c" * 64,
            "PPU_CI_GLM53_MODEL_REVISION": "d" * 40,
        }
        base_env.pop("PPU_CI_POD_STOP_GRACE_SECONDS", None)

        unset_res = subprocess.run(
            [sys.executable, "-B", "-c", py_code],
            cwd=REPO_ROOT,
            env=base_env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        self.assertNotIn("PPU_CI_POD_STOP_GRACE_SECONDS", json.loads(unset_res.stdout))

        for valid in ("2", "25"):
            set_res = subprocess.run(
                [sys.executable, "-B", "-c", py_code],
                cwd=REPO_ROOT,
                env={**base_env, "PPU_CI_POD_STOP_GRACE_SECONDS": valid},
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            self.assertEqual(
                json.loads(set_res.stdout).get("PPU_CI_POD_STOP_GRACE_SECONDS"), valid
            )

        for bad in ("abc", "-1", "26", "30", "18446744073709551616"):
            bad_res = subprocess.run(
                [sys.executable, "-B", "-c", py_code],
                cwd=REPO_ROOT,
                env={**base_env, "PPU_CI_POD_STOP_GRACE_SECONDS": bad},
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertNotEqual(bad_res.returncode, 0)

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            grace_out = root / "grace.out"
            pod_copy, _artifacts, _chown_log, env = self._prepare_pod_sandbox(
                root,
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$PPU_CI_POD_STOP_GRACE_SECONDS\" > {str(grace_out)!r}\n",
                grace_s=2,
            )
            env["PPU_CI_POD_STOP_GRACE_SECONDS"] = "18446744073709551616"
            subprocess.run(["bash", str(pod_copy)], env=env, timeout=10, check=True)
            self.assertEqual(grace_out.read_text(encoding="utf-8").strip(), "22")

    def test_retention_rejects_evalscope_symlinks(self):
        sha = "a" * 40
        # 1) regular evalscope review artifact is retained
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            source = root / "scratch"
            (source / "results/evalscope/sub").mkdir(parents=True)
            (source / "launcher.log").write_text("ok\n", encoding="utf-8")
            (source / "provenance.json").write_text(
                json.dumps(
                    {
                        "runtime_image": "@sha256:" + "d" * 64,
                        "recipe_tree_sha256": "c" * 64,
                    }
                ),
                encoding="utf-8",
            )
            (source / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            (source / "results/evalscope/sub/review.json").write_text(
                json.dumps({"acc": 1.0}), encoding="utf-8"
            )
            env = {
                "TIER": "model_sanity",
                "MODEL_KEY": "glm-5.3",
                "PPU_CI_SOURCE_SHA": sha,
                "GITHUB_RUN_ID": "2001",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_WORKSPACE": str(root / "workspace"),
                "PPU_CI_ARTIFACT_DIR": str(source),
                "RECIPE_OUTCOME": "success",
            }
            retain(env)
            dest = (
                archive
                / "sglang/logs/sglang-for-sail/2001-1"
                / sha[:12]
                / "model_sanity/glm-5.3"
            )
            index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertIn("results/evalscope/sub/review.json", index["files"])

        # 2) file symlink and dir symlink inside evalscope must fail closed
        for outcome in ("success", "failure"):
            for kind in ("file_symlink", "dir_symlink"):
                with (
                    self.subTest(outcome=outcome, kind=kind),
                    tempfile.TemporaryDirectory() as raw_root,
                ):
                    root = Path(raw_root).resolve()
                    archive = root / "archive"
                    archive.mkdir(mode=0o700)
                    outside = root / "outside"
                    outside.mkdir()
                    (outside / "secret.json").write_text(
                        '{"secret":1}\n', encoding="utf-8"
                    )
                    source = root / "scratch"
                    (source / "results/evalscope").mkdir(parents=True)
                    (source / "launcher.log").write_text("ok\n", encoding="utf-8")
                    (source / "provenance.json").write_text(
                        json.dumps(
                            {
                                "runtime_image": "@sha256:" + "d" * 64,
                                "recipe_tree_sha256": "c" * 64,
                            }
                        ),
                        encoding="utf-8",
                    )
                    (source / "results/summary.json").write_text(
                        json.dumps({"outcome": "pass"}), encoding="utf-8"
                    )
                    if kind == "file_symlink":
                        (source / "results/evalscope/review.json").symlink_to(
                            outside / "secret.json"
                        )
                    else:
                        (source / "results/evalscope/sub").symlink_to(outside)
                    env = {
                        "TIER": "model_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "2002",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": outcome,
                    }
                    with self.assertRaises(ValueError):
                        retain(env)
                    report_path = root / "public.json"
                    with (
                        patch.dict(os.environ, env),
                        patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                    ):
                        self.assertEqual(report_recipe(), 1)
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    validate(result)
                    self.assertEqual(result["outcome"], "fail")
                    self.assertIs(result["private_retention"], False)
                    self.assertEqual(result["failure_phase"], "private_retention")

    def test_stop_workload_handles_ps_failures_without_hanging_or_leaking(self):
        real_ps = next(
            (
                str(Path(d) / "ps")
                for d in os.environ.get("PATH", "").split(os.pathsep)
                if d and (Path(d) / "ps").is_file()
            ),
            "/bin/ps",
        )
        # Subtest A: first ps fails immediately; workload leader ignores SIGTERM.
        with (
            self.subTest(case="first_ps_fails"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root)
            leader_pid_file = root / "leader.pid"
            ps_count_file = root / "ps.count"
            container_sh = (
                "#!/usr/bin/env bash\n"
                "trap '' TERM\n"
                f'printf "%s" "$$" > "{leader_pid_file}"\n'
                "while true; do sleep 1; done\n"
            )
            pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=1
            )
            _write_exec(
                root / "bin/ps",
                f"#!{sys.executable}\n"
                "import os, pathlib, sys\n"
                "p = pathlib.Path(os.environ['SHIM_PS_COUNT_FILE'])\n"
                "n = int(p.read_text()) + 1 if p.exists() else 1\n"
                "p.write_text(str(n))\n"
                "if n >= int(os.environ['SHIM_PS_FAIL_FROM']):\n"
                "    raise SystemExit(1)\n"
                f"os.execv({real_ps!r}, [{real_ps!r}, *sys.argv[1:]])\n",
            )
            env["SHIM_PS_COUNT_FILE"] = str(ps_count_file)
            env["SHIM_PS_FAIL_FROM"] = "1"
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    leader_pid = int(_wait_for_file(leader_pid_file, timeout_s=10.0))
                    time.sleep(0.2)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=4.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 4.0)
                    _wait_pid_dead(leader_pid, timeout_s=2.0)
                finally:
                    if leader_pid_file.is_file():
                        try:
                            os.kill(int(leader_pid_file.read_text()), signal.SIGKILL)
                        except (ValueError, ProcessLookupError, OSError):
                            pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))

        # Subtest B: first ps discovers runner+server, subsequent ps calls fail.
        with (
            self.subTest(case="second_ps_fails"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root)
            server_pid_file = root / "server.pid"
            runner_pid_file = root / "runner.pid"
            check_pids_file = root / "check.pids"
            live_out_file = root / "chown-live.pids"
            ps_count_file = root / "ps.count"
            stub_server = root / "stub_server.py"
            stub_server.write_text(
                "import os, pathlib, signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            container_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "cleanup() { :; }\n"
                "trap cleanup EXIT\n"
                f"{sys.executable} -B - <<'PY'\n"
                "import os, pathlib, sys\n"
                f"pathlib.Path({str(runner_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                "import recipe_runner\n"
                "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}], 'server_env': {{}}}}\n"
                "with recipe_runner.server(cfg, 'fast_full', {}, 60):\n"
                "    pass\n"
                "PY\n"
            )
            pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=1
            )
            _write_exec(
                root / "bin/ps",
                f"#!{sys.executable}\n"
                "import os, pathlib, sys\n"
                "p = pathlib.Path(os.environ['SHIM_PS_COUNT_FILE'])\n"
                "n = int(p.read_text()) + 1 if p.exists() else 1\n"
                "p.write_text(str(n))\n"
                "if n >= int(os.environ['SHIM_PS_FAIL_FROM']):\n"
                "    raise SystemExit(1)\n"
                f"os.execv({real_ps!r}, [{real_ps!r}, *sys.argv[1:]])\n",
            )
            env["SHIM_PS_COUNT_FILE"] = str(ps_count_file)
            env["SHIM_PS_FAIL_FROM"] = "2"
            env["SHIM_CHOWN_CHECK_PIDS_FILE"] = str(check_pids_file)
            env["SHIM_CHOWN_LIVE_OUT"] = str(live_out_file)
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    runner_pid = int(_wait_for_file(runner_pid_file, timeout_s=10.0))
                    server_pid = int(_wait_for_file(server_pid_file, timeout_s=10.0))
                    check_pids_file.write_text(
                        f"{runner_pid} {server_pid}\n", encoding="utf-8"
                    )
                    time.sleep(0.2)
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=6.0)
                    self.assertEqual(rc, 143)
                    _wait_pid_dead(runner_pid, timeout_s=2.0)
                    _wait_pid_dead(server_pid, timeout_s=2.0)
                finally:
                    for pid_file in (server_pid_file, runner_pid_file):
                        if pid_file.is_file():
                            try:
                                os.kill(int(pid_file.read_text()), signal.SIGKILL)
                            except (ValueError, ProcessLookupError, OSError):
                                pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))
            self.assertEqual(live_out_file.read_text(encoding="utf-8").strip(), "")

    def test_stalled_ps_scan_still_signals_workload_and_runs_chown_within_deadline(
        self,
    ):
        real_ps = next(
            (
                str(Path(d) / "ps")
                for d in os.environ.get("PATH", "").split(os.pathsep)
                if d and (Path(d) / "ps").is_file()
            ),
            "/bin/ps",
        )
        # 1) First ps stalls 32s (> 30s K8s window) with default grace=22:
        #    SIGTERM-handling worker must still get SIGTERM + finish chown within < 5s.
        with (
            self.subTest(case="first_ps_stalls_32s_grace_22"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root)
            ready = root / "ready"
            got_term = root / "got-term"
            ps_first = root / "first-scan"
            worker = root / "worker.py"
            worker.write_text(
                "import os, pathlib, signal, sys, time\n"
                "def on_term(*_args):\n"
                "    pathlib.Path(sys.argv[2]).touch()\n"
                "    raise SystemExit(0)\n"
                "signal.signal(signal.SIGTERM, on_term)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(55)\n",
                encoding="utf-8",
            )
            container_sh = f'#!/usr/bin/env bash\nexec {sys.executable} -B "{worker}" "{ready}" "{got_term}"\n'
            pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=22
            )
            _write_exec(
                root / "bin/ps",
                f"#!{sys.executable}\n"
                "import os, pathlib, sys, time\n"
                f"flag = pathlib.Path({str(ps_first)!r})\n"
                "if not flag.exists():\n"
                "    flag.touch()\n"
                "    time.sleep(32)\n"
                f"os.execv({real_ps!r}, [{real_ps!r}, *sys.argv[1:]])\n",
            )
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    worker_pid = int(_wait_for_file(ready, timeout_s=10.0))
                    time.sleep(0.2)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=5.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 5.0)
                    _wait_pid_dead(worker_pid, timeout_s=2.0)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
            self.assertTrue(got_term.is_file())
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))

        # 2) Every ps stalls 10s and worker ignores SIGTERM with grace=1:
        #    deadline starts at signal receipt, escalates to SIGKILL, and runs chown in < 5s.
        with (
            self.subTest(case="all_ps_stall_grace_1_sigkill"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root)
            ready = root / "ready"
            worker = root / "worker.py"
            worker.write_text(
                "import os, pathlib, signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(55)\n",
                encoding="utf-8",
            )
            container_sh = (
                f'#!/usr/bin/env bash\nexec {sys.executable} -B "{worker}" "{ready}"\n'
            )
            pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=1
            )
            _write_exec(
                root / "bin/ps",
                f"#!{sys.executable}\nimport time\ntime.sleep(10)\n",
            )
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    worker_pid = int(_wait_for_file(ready, timeout_s=10.0))
                    time.sleep(0.2)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=5.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 5.0)
                    _wait_pid_dead(worker_pid, timeout_s=2.0)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))

    def test_multinode_rank1_rendezvous_is_interruptible_on_sigterm(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            container_sh = "#!/usr/bin/env bash\nsleep 60\n"
            pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=2, grace_s=2
            )
            _write_exec(
                root / "workspace/scripts/ci/ppu/recipe_multinode_rendezvous.sh",
                (REPO_ROOT / "scripts/ci/ppu/recipe_multinode_rendezvous.sh").read_text(
                    encoding="utf-8"
                ),
            )
            env["NODE_RANK"] = "1"
            env["RECIPE_RENDEZVOUS_POLL_S"] = "2"
            phase_file = artifacts / "ranks/rank-1/worker-phase.txt"
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    deadline = time.monotonic() + 10.0
                    while not (
                        phase_file.is_file()
                        and phase_file.read_text(encoding="utf-8").strip()
                        == "multinode_network"
                    ):
                        if time.monotonic() >= deadline:
                            self.fail("rank 1 did not enter multinode_network")
                        time.sleep(0.05)
                    time.sleep(0.2)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=5.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 5.0)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
            self.assertEqual(
                (artifacts / "ranks/rank-1.status").read_text(encoding="utf-8").strip(),
                "143",
            )
            exit_doc = json.loads(
                (artifacts / "ranks/barrier/exit-rank-1.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(exit_doc["exit_code"], 143)
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))

    def test_partial_report_survives_truncated_json_and_evalscope_rejects_other_suffix_symlinks(
        self,
    ):
        sha = "a" * 40
        # 1) Truncated JSON from SIGKILL: failure stays retained, success fails closed.
        for outcome, expected_retained, expected_phase in (
            ("failure", True, "cluster_worker"),
            ("success", False, "private_retention"),
        ):
            with (
                self.subTest(case="truncated_json", outcome=outcome),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                source = root / "scratch"
                (source / "results").mkdir(parents=True)
                (source / "launcher.log").write_text("killed\n", encoding="utf-8")
                (source / "recipe-phase.txt").write_text(
                    "cluster_worker\n", encoding="utf-8"
                )
                (source / "provenance.json").write_text(
                    json.dumps(
                        {
                            "runtime_image": "@sha256:" + "d" * 64,
                            "recipe_tree_sha256": "c" * 64,
                        }
                    ),
                    encoding="utf-8",
                )
                (source / "results/summary.json").write_text(
                    '{"outcome":', encoding="utf-8"
                )
                (source / "runtime-versions.json").write_text("{", encoding="utf-8")
                env = {
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "glm-5.3",
                    "PPU_CI_SOURCE_SHA": sha,
                    "GITHUB_RUN_ID": "2010",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": outcome,
                }
                report_path = root / "public.json"
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                ):
                    self.assertEqual(report_recipe(), 1)
                result = json.loads(report_path.read_text(encoding="utf-8"))
                validate(result)
                self.assertEqual(result["outcome"], "fail")
                self.assertIs(result["private_retention"], expected_retained)
                self.assertEqual(result["failure_phase"], expected_phase)

        # 2) Non-.json/.jsonl/.log symlink inside results/evalscope/ must fail closed.
        with (
            self.subTest(case="evalscope_txt_symlink"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            outside = root / "outside"
            outside.mkdir()
            (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
            source = root / "scratch"
            (source / "results/evalscope").mkdir(parents=True)
            (source / "launcher.log").write_text("ok\n", encoding="utf-8")
            (source / "provenance.json").write_text("{}", encoding="utf-8")
            (source / "results/summary.json").write_text(
                '{"outcome":"pass"}\n', encoding="utf-8"
            )
            (source / "results/evalscope/review.txt").symlink_to(outside / "secret.txt")
            with self.assertRaises(ValueError):
                retain(
                    {
                        "TIER": "model_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "2011",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": "failure",
                    }
                )

    def test_signal_before_setsid_still_stops_workload_without_hanging(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            pre_setsid_marker = root / "pre_setsid.entered"
            container_sh = "#!/usr/bin/env bash\nset -euo pipefail\nsleep 30\n"
            pod_copy, _artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, grace_s=1
            )
            py_shim = root / "bin/python3"
            py_shim.unlink()
            _write_exec(
                py_shim,
                (
                    f"#!{sys.executable}\n"
                    "import os, pathlib, sys, time\n"
                    'if "-c" in sys.argv and any("os.setsid()" in a for a in sys.argv):\n'
                    '    marker = os.environ.get("SHIM_PRE_SETSID_MARKER")\n'
                    "    if marker and not os.path.exists(marker):\n"
                    '        pathlib.Path(marker).write_text(str(os.getpid()), encoding="utf-8")\n'
                    "        time.sleep(8.0)\n"
                    "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
                ),
            )
            env["SHIM_PRE_SETSID_MARKER"] = str(pre_setsid_marker)
            pre_setsid_pid = None
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    pre_setsid_pid = int(
                        _wait_for_file(pre_setsid_marker, timeout_s=10.0)
                    )
                    time.sleep(0.15)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=3.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 3.0)
                    _wait_pid_dead(pre_setsid_pid, timeout_s=1.0)
                finally:
                    if pre_setsid_pid is not None:
                        try:
                            os.kill(pre_setsid_pid, signal.SIGKILL)
                        except (ProcessLookupError, OSError):
                            pass
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
            self.assertIn("--reference=", chown_log.read_text(encoding="utf-8"))

    def test_multinode_rank0_wait_workers_exit_interruptible_on_sigterm(self):
        import socket

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()

            server_pid_file = root / "server.pid"
            barrier_dir = root / "barrier"
            barrier_dir.mkdir()
            stub_server = root / "stub_http_server.py"
            stub_server.write_text(
                "import http.server, os, pathlib, signal, sys\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "class Handler(http.server.BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n"
                "        self.send_response(200)\n"
                "        self.end_headers()\n"
                '        self.wfile.write(b"ok")\n'
                "    def log_message(self, fmt, *args):\n"
                "        pass\n"
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                'http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()\n',
                encoding="utf-8",
            )
            driver = root / "driver.py"
            driver.write_text(
                "import pathlib, sys\n"
                f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                "import recipe_runner\n"
                f"recipe_runner.HOST = 'http://127.0.0.1:{port}'\n"
                "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}, {str(port)!r}], 'server_env': {{}}}}\n"
                "with recipe_runner.server(\n"
                "    cfg,\n"
                "    'fast_full',\n"
                "    {},\n"
                "    15,\n"
                "    nnodes=2,\n"
                "    node_rank=0,\n"
                "    dist_init_addr='127.0.0.1:29500',\n"
                f"    barrier_dir=pathlib.Path({str(barrier_dir)!r}),\n"
                "    signal_done_on_exit=True,\n"
                "):\n"
                "    pass\n",
                encoding="utf-8",
            )
            artifacts = root / "artifacts"
            artifacts.mkdir(mode=0o700)
            env = {
                key: val
                for key, val in os.environ.items()
                if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
            }
            env.update(
                {
                    "NO_PROXY": "127.0.0.1,localhost",
                    "no_proxy": "127.0.0.1,localhost",
                    "PPU_CI_ARTIFACT_DIR": str(artifacts),
                    "PPU_CI_POD_STOP_GRACE_SECONDS": "1",
                }
            )
            server_pid = None
            with subprocess.Popen(
                [sys.executable, "-B", str(driver)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    server_pid = int(_wait_for_file(server_pid_file, timeout_s=10.0))
                    rank0_done = json.loads(
                        _wait_for_file(barrier_dir / "rank0.done", timeout_s=10.0)
                    )
                    self.assertEqual(rank0_done.get("status"), "ok")
                    time.sleep(0.2)
                    t0 = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    rc = proc.wait(timeout=4.0)
                    elapsed = time.monotonic() - t0
                    self.assertEqual(rc, 143)
                    self.assertLess(elapsed, 4.0)
                    _wait_pid_dead(server_pid, timeout_s=2.0)
                finally:
                    if server_pid is not None:
                        try:
                            os.kill(server_pid, signal.SIGKILL)
                        except (ProcessLookupError, OSError):
                            pass
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)

    def test_detached_session_receives_single_graceful_signal_without_duplicate_pid_delivery(
        self,
    ):
        pod_text = POD_SCRIPT.read_text(encoding="utf-8")
        py_start = pod_text.index("<<'PY'")
        py_start = pod_text.index("\n", py_start) + 1
        py_end = pod_text.index("\nPY\n", py_start)
        helper_code = pod_text[py_start:py_end]

        calls = []

        class _FakeProc:
            returncode = 0

            def __init__(self, stdout_text):
                self._stdout_text = stdout_text
                self.stdout = None

            def communicate(self, timeout=None):
                return self._stdout_text, ""

            def poll(self):
                return self.returncode

        ps_snapshots = iter(
            [
                "  200   100   200 S\n  201   200   200 S\n",
                "",
            ]
        )

        def fake_popen(*_args, **_kwargs):
            return _FakeProc(next(ps_snapshots, ""))

        def fake_killpg(pgid, sig):
            calls.append(("killpg", pgid, sig))

        def fake_kill(pid, sig):
            calls.append(("kill", pid, sig))

        with (
            patch.object(sys, "argv", ["helper", "100", "TERM", "2"]),
            patch.object(os, "getpid", return_value=999),
            patch.object(os, "getppid", return_value=50),
            patch.object(os, "getpgrp", return_value=50),
            patch.object(subprocess, "Popen", side_effect=fake_popen),
            patch.object(os, "killpg", side_effect=fake_killpg),
            patch.object(os, "kill", side_effect=fake_kill),
            patch.object(time, "sleep", return_value=None),
        ):
            ns = {}
            with self.assertRaises(SystemExit) as ctx:
                exec(compile(helper_code, str(POD_SCRIPT), "exec"), ns, ns)
            self.assertEqual(ctx.exception.code, 0)

        self.assertEqual(
            calls,
            [("killpg", 200, signal.SIGTERM)],
        )


if __name__ == "__main__":
    unittest.main()
