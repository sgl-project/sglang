# SPDX-License-Identifier: Apache-2.0
"""Docker engine image entrypoint dispatch, quoting, exec PID, and signal invariants.

Guards backwards-compatible invocation of ``docker/entrypoint.sh`` across server
flags, positional model paths (including existing local directories), legacy
``python3 -m sglang.launch_server`` commands, arbitrary executables/shells,
empty arguments, exit code propagation, and direct SIGTERM delivery via ``exec``.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]
ENTRYPOINT = REPO_ROOT / "docker" / "entrypoint.sh"

_RECORD_STUB = textwrap.dedent(
    """\
    #!/bin/sh
    exec "$REAL_PYTHON" -c '
    import json, os, sys
    print(json.dumps({"pid": os.getpid(), "argv": sys.argv[1:]}))
    sys.exit(int(os.environ.get("STUB_EXIT_CODE", "0")))
    ' "$(basename "$0")" "$@"
    """
)

_SIGTERM_STUB = textwrap.dedent(
    """\
    #!/bin/sh
    exec "$REAL_PYTHON" -c '
    import signal, sys, time
    def _handle(_signum, _frame):
        print("caught SIGTERM", flush=True)
        sys.exit(143)
    signal.signal(signal.SIGTERM, _handle)
    print("ready", flush=True)
    time.sleep(30)
    ' "$@"
    """
)


class TestDockerEntrypoint(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="sglang-entrypoint-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stub_bin = self.tmp / "bin"
        self.stub_bin.mkdir()
        for name in ("python3", "python", "sglang"):
            self._install_stub(name, _RECORD_STUB)

    def _install_stub(self, name: str, content: str) -> Path:
        path = self.stub_bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)
        return path

    def _env(self, extra=None):
        env = os.environ.copy()
        env["PATH"] = f"{self.stub_bin}:{env.get('PATH', '')}"
        env["REAL_PYTHON"] = sys.executable
        if extra:
            env.update(extra)
        return env

    def _run_entrypoint(self, args, *, env_extra=None, stdin_data=None, cwd=None):
        proc = subprocess.Popen(
            [str(ENTRYPOINT), *args],
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env(env_extra),
            cwd=cwd,
            text=True,
        )
        stdout, stderr = proc.communicate(input=stdin_data, timeout=15)
        return proc, stdout, stderr

    def test_flags_launch_server_with_exec(self):
        cases = (
            ["--model-path", "Qwen/Qwen3-0.6B", "--host", "0.0.0.0", "--port", "30000"],
            ["-h"],
        )
        for args in cases:
            with self.subTest(args=args):
                proc, stdout, stderr = self._run_entrypoint(args)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(stderr, "")
                payload = json.loads(stdout)
                self.assertEqual(payload["pid"], proc.pid)
                self.assertEqual(
                    payload["argv"],
                    ["python3", "-m", "sglang.launch_server", *args],
                )

    def test_positional_model_path_hf_id_and_local_dir(self):
        model_dir = self.tmp / "local model dir"
        model_dir.mkdir()
        cases = (
            ["Qwen/Qwen3-0.6B", "--host", "0.0.0.0", "--port", "30000"],
            [str(model_dir), "--tp", "2"],
        )
        for args in cases:
            with self.subTest(args=args):
                proc, stdout, stderr = self._run_entrypoint(args)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(stderr, "")
                payload = json.loads(stdout)
                self.assertEqual(payload["pid"], proc.pid)
                self.assertEqual(
                    payload["argv"],
                    ["python3", "-m", "sglang.launch_server", "--model-path", *args],
                )

    def test_legacy_explicit_launch_server_execs_with_deprecation_notice(self):
        full_python3 = str(self.stub_bin / "python3")
        cases = (
            ["python3", "-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3-0.6B"],
            ["python", "-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3-0.6B"],
            ["python3", "-u", "-m", "sglang.launch_server", "--port", "30000"],
            [full_python3, "-m", "sglang.launch_server", "--port", "30000"],
            ["python3", "-msglang.launch_server", "--port", "30000"],
        )
        for args in cases:
            with self.subTest(args=args):
                proc, stdout, stderr = self._run_entrypoint(args)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertIn("deprecated", stderr.lower())
                payload = json.loads(stdout)
                self.assertEqual(payload["pid"], proc.pid)
                expected_cmd = os.path.basename(args[0])
                self.assertEqual(payload["argv"], [expected_cmd, *args[1:]])

    def test_non_server_python_invocations_have_no_notice(self):
        cases = (
            ["python3", "-c", "import sglang"],
            ["python3", "-m", "pytest", "test/"],
            ["python3", "-m", "sglang.bench_serving", "--backend", "sglang"],
        )
        for args in cases:
            with self.subTest(args=args):
                proc, stdout, stderr = self._run_entrypoint(args)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(stderr, "")
                payload = json.loads(stdout)
                self.assertEqual(payload["pid"], proc.pid)
                self.assertEqual(payload["argv"], args)

    def test_executables_and_shells_exec_unchanged(self):
        proc, stdout, stderr = self._run_entrypoint(
            ["sglang", "serve", "Qwen/Qwen3-0.6B", "--port", "30000"]
        )
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stderr, "")
        payload = json.loads(stdout)
        self.assertEqual(payload["pid"], proc.pid)
        self.assertEqual(
            payload["argv"], ["sglang", "serve", "Qwen/Qwen3-0.6B", "--port", "30000"]
        )

        proc, stdout, stderr = self._run_entrypoint(["bash", "-c", "echo from-bash"])
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertEqual(stdout.strip(), "from-bash")

        proc, stdout, stderr = self._run_entrypoint(["/bin/sh", "-c", "printf ok"])
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertEqual(stdout, "ok")

        custom_script = self.tmp / "custom_tool.sh"
        custom_script.write_text(_RECORD_STUB, encoding="utf-8")
        custom_script.chmod(0o755)
        proc, stdout, stderr = self._run_entrypoint(
            ["./custom_tool.sh", "arg with space"], cwd=str(self.tmp)
        )
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stderr, "")
        payload = json.loads(stdout)
        self.assertEqual(payload["pid"], proc.pid)
        self.assertEqual(payload["argv"], ["custom_tool.sh", "arg with space"])

    def test_empty_args_falls_back_to_shell(self):
        proc, stdout, stderr = self._run_entrypoint(
            [], stdin_data="echo empty-args-shell\n"
        )
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stdout.strip(), "empty-args-shell")

    def test_quoting_preserves_spaces_and_metacharacters(self):
        tricky = 'a "quoted" $HOME * ; echo injected'
        args = ["--model-path", "/models/my model", "--served-model-name", tricky]
        proc, stdout, stderr = self._run_entrypoint(args)
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertEqual(
            json.loads(stdout)["argv"],
            ["python3", "-m", "sglang.launch_server", *args],
        )

    def test_exit_code_propagation(self):
        cases = (
            (["--model-path", "m"], {"STUB_EXIT_CODE": "42"}, 42),
            (["Qwen/Qwen3-0.6B"], {"STUB_EXIT_CODE": "7"}, 7),
            (
                ["python3", "-m", "sglang.launch_server", "--model-path", "m"],
                {"STUB_EXIT_CODE": "23"},
                23,
            ),
            (["bash", "-c", "exit 17"], None, 17),
        )
        for args, env_extra, expected_rc in cases:
            with self.subTest(args=args, expected_rc=expected_rc):
                proc, _, _ = self._run_entrypoint(args, env_extra=env_extra)
                self.assertEqual(proc.returncode, expected_rc)

    def test_sigterm_forwarded_directly_to_server_process(self):
        self._install_stub("python3", _SIGTERM_STUB)
        proc = subprocess.Popen(
            [str(ENTRYPOINT), "--model-path", "Qwen/Qwen3-0.6B"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env(),
            text=True,
        )
        try:
            ready_line = proc.stdout.readline()
            self.assertEqual(ready_line.strip(), "ready")
            proc.send_signal(signal.SIGTERM)
            stdout_rest, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 143, stderr)
            self.assertEqual(stdout_rest.strip(), "caught SIGTERM")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    unittest.main(verbosity=2)
