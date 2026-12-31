import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.utils import process as process_utils
from sglang.srt.utils.process import kill_process_tree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ExitSentinel(BaseException):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


class TestKillProcessTree(CustomTestCase):
    def test_self_kill_fallback_exits_without_flushing(self):
        for kwargs, expected_code in [
            ({}, 1),
            ({"self_exit_code": 0}, 0),
            ({"self_exit_code": 42}, 42),
        ]:
            with self.subTest(kwargs=kwargs):
                events = []
                fake_child = MagicMock(pid=999999)
                fake_child.kill.side_effect = lambda: events.append("child_kill")
                fake_self = MagicMock(pid=os.getpid())
                fake_self.children.return_value = [fake_child]
                # Simulate container PID 1 where self-sent SIGKILL returns normally.
                fake_self.kill.side_effect = lambda: events.append("self_kill")

                fake_stdout = MagicMock()
                fake_stdout.flush.side_effect = AssertionError(
                    "must not synchronously flush stdout before os._exit"
                )
                fake_stderr = MagicMock()
                fake_stderr.flush.side_effect = AssertionError(
                    "must not synchronously flush stderr before os._exit"
                )

                def fake_exit(code):
                    events.append(("os_exit", code))
                    raise _ExitSentinel(code)

                with (
                    patch.object(
                        process_utils.psutil, "Process", return_value=fake_self
                    ),
                    patch.object(process_utils.sys, "stdout", fake_stdout),
                    patch.object(process_utils.sys, "stderr", fake_stderr),
                    patch.object(process_utils.os, "_exit", side_effect=fake_exit),
                ):
                    with self.assertRaises(_ExitSentinel) as ctx:
                        kill_process_tree(os.getpid(), **kwargs)

                self.assertEqual(ctx.exception.code, expected_code)
                self.assertEqual(
                    events,
                    [
                        "child_kill",
                        "self_kill",
                        ("os_exit", expected_code),
                    ],
                )
                self.assertEqual(fake_self.kill.call_count, 1)
                fake_self.send_signal.assert_not_called()
                fake_stdout.flush.assert_not_called()
                fake_stderr.flush.assert_not_called()

    def test_background_thread_fallback_terminates_whole_subprocess(self):
        sglang_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.abspath(process_utils.__file__))
                )
            )
        )
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{sglang_root}:{existing}" if existing else sglang_root

        for call_expr, expected_rc in [
            ("kill_process_tree(os.getpid())", 1),
            ("kill_process_tree(os.getpid(), self_exit_code=0)", 0),
        ]:
            with self.subTest(call_expr=call_expr):
                script = (
                    "import os, sys, threading\n"
                    "import psutil\n"
                    "from sglang.srt.utils.process import kill_process_tree\n"
                    "psutil.Process.children = lambda self, recursive=True: []\n"
                    "psutil.Process.kill = lambda self: None\n"
                    "def worker():\n"
                    f"    {call_expr}\n"
                    "t = threading.Thread(target=worker, daemon=True)\n"
                    "t.start()\n"
                    "threading.Event().wait(10)\n"
                    "sys.exit(99)\n"
                )
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, expected_rc, result.stderr)

    def test_include_parent_false_and_none_parent_pid_keep_parent_alive(self):
        sglang_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.abspath(process_utils.__file__))
                )
            )
        )
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{sglang_root}:{existing}" if existing else sglang_root

        for call_expr in [
            "kill_process_tree(os.getpid(), include_parent=False, wait_timeout=10)",
            "kill_process_tree(None, wait_timeout=10)",
        ]:
            with self.subTest(call_expr=call_expr):
                script = (
                    "import os, subprocess, sys\n"
                    "from sglang.srt.utils.process import kill_process_tree\n"
                    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                    f"{call_expr}\n"
                    "assert child.wait(timeout=5) != 0\n"
                )
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
