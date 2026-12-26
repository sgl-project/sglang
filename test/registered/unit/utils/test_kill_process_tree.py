# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for process lifecycle helpers in sglang.srt.utils.process."""

import os
import subprocess
import sys
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil

from sglang.srt.utils import process
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_SRT_PROCESS_PATH = (
    Path(__file__).resolve().parents[4] / "python/sglang/srt/utils/process.py"
)


class _ExitCalled(BaseException):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


class TestKillProcessTree(CustomTestCase):
    def test_self_kill_falls_back_to_os_exit_nonzero(self):
        """When SIGKILL to self is ignored (e.g. PID 1), exit non-zero via os._exit."""
        child = MagicMock()
        child.pid = 999999
        parent = MagicMock()
        parent.children.return_value = [child]
        # Simulate PID 1 on Linux where self-SIGKILL is a no-op.
        parent.kill.return_value = None

        def fake_exit(code: int):
            raise _ExitCalled(code)

        with (
            patch.object(process.psutil, "Process", return_value=parent),
            patch.object(process.os, "_exit", side_effect=fake_exit) as mock_exit,
        ):
            with self.assertRaises(_ExitCalled) as ctx:
                process.kill_process_tree(os.getpid())

        child.kill.assert_called_once()
        parent.kill.assert_called_once()
        mock_exit.assert_called_once_with(1)
        self.assertEqual(ctx.exception.code, 1)

    def test_self_kill_respects_custom_exit_code(self):
        """Custom exit_code is forwarded to os._exit when self-SIGKILL is ignored."""
        parent = MagicMock()
        parent.children.return_value = []
        parent.kill.return_value = None

        def fake_exit(code: int):
            raise _ExitCalled(code)

        with (
            patch.object(process.psutil, "Process", return_value=parent),
            patch.object(process.os, "_exit", side_effect=fake_exit) as mock_exit,
        ):
            with self.assertRaises(_ExitCalled) as ctx:
                process.kill_process_tree(os.getpid(), exit_code=42)

        parent.kill.assert_called_once()
        mock_exit.assert_called_once_with(42)
        self.assertEqual(ctx.exception.code, 42)

    def test_self_kill_stream_flush_error_still_exits(self):
        """A flush error (e.g. reentrant flush in a signal handler) must not block os._exit."""
        parent = MagicMock()
        parent.children.return_value = []
        parent.kill.return_value = None
        broken_stdout = MagicMock()
        broken_stdout.flush.side_effect = RuntimeError("reentrant call")
        broken_stderr = MagicMock()
        broken_stderr.flush.side_effect = OSError("broken pipe")

        def fake_exit(code: int):
            raise _ExitCalled(code)

        with (
            patch.object(process.psutil, "Process", return_value=parent),
            patch.object(process.sys, "stdout", broken_stdout),
            patch.object(process.sys, "stderr", broken_stderr),
            patch.object(process.os, "_exit", side_effect=fake_exit) as mock_exit,
        ):
            with self.assertRaises(_ExitCalled) as ctx:
                process.kill_process_tree(os.getpid())

        mock_exit.assert_called_once_with(1)
        self.assertEqual(ctx.exception.code, 1)

    @unittest.skipUnless(os.name == "posix", "requires POSIX process semantics")
    def test_pid1_simulated_subprocess_exits_nonzero_and_kills_child(self):
        """Real subprocess: ignored self-SIGKILL still kills children and exits non-zero,
        and cannot be swallowed by `except BaseException`."""
        script = textwrap.dedent(
            """
            import importlib.util
            import os
            import subprocess
            import sys
            import types

            import psutil

            # Stub runtime_context so the test subprocess loads process.py directly
            # without importing GPU/torch dependencies.
            sglang_pkg = types.ModuleType("sglang")
            srt_pkg = types.ModuleType("sglang.srt")
            rt_ctx = types.ModuleType("sglang.srt.runtime_context")
            rt_ctx.get_parallel = lambda: None
            sys.modules["sglang"] = sglang_pkg
            sys.modules["sglang.srt"] = srt_pkg
            sys.modules["sglang.srt.runtime_context"] = rt_ctx

            spec = importlib.util.spec_from_file_location("srt_process", sys.argv[1])
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(600)"]
            )
            print(child.pid, flush=True)

            orig_kill = psutil.Process.kill
            my_pid = os.getpid()

            def pid1_like_kill(self):
                if self.pid == my_pid:
                    return None
                return orig_kill(self)

            psutil.Process.kill = pid1_like_kill

            try:
                mod.kill_process_tree(my_pid)
            except BaseException:
                # os._exit must bypass BaseException / SystemExit handlers.
                os._exit(99)
            os._exit(98)
            """
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script, str(_SRT_PROCESS_PATH)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_pid = None
        try:
            assert proc.stdout is not None
            child_pid_line = proc.stdout.readline().strip()
            self.assertTrue(
                child_pid_line.isdigit(),
                f"Expected child pid, got {child_pid_line!r}; stderr={proc.stderr.read()}",
            )
            child_pid = int(child_pid_line)
            returncode = proc.wait(timeout=10)
            self.assertEqual(
                returncode,
                1,
                f"Expected exit code 1, got {returncode}; stderr={proc.stderr.read()}",
            )

            # Wait briefly for the OS to reap the killed child process.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if not psutil.pid_exists(child_pid):
                    break
                try:
                    if psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE:
                        break
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)

            still_alive = False
            if psutil.pid_exists(child_pid):
                try:
                    still_alive = (
                        psutil.Process(child_pid).status() != psutil.STATUS_ZOMBIE
                    )
                except psutil.NoSuchProcess:
                    still_alive = False
            self.assertFalse(
                still_alive,
                f"Child process {child_pid} was still alive after kill_process_tree",
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            if child_pid is not None and psutil.pid_exists(child_pid):
                try:
                    psutil.Process(child_pid).kill()
                except psutil.NoSuchProcess:
                    pass


if __name__ == "__main__":
    unittest.main()
