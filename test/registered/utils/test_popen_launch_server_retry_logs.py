"""popen_launch_server must isolate seekable return_stdout_stderr capture sinks from failed offline launch attempts when an online retry runs, while keeping full console output across both attempts."""

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import sglang.test.test_utils as test_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, popen_launch_server

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _LockedStringIO(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        with self._lock:
            return super().write(s)

    def flush(self) -> None:
        with self._lock:
            super().flush()

    def getvalue(self) -> str:
        with self._lock:
            return super().getvalue()


class _ConcurrencyDetectingStringIO(io.StringIO):
    """Detects overlapping write() calls when a shared sink lacks serialization."""

    def __init__(self) -> None:
        super().__init__()
        self._state_lock = threading.Lock()
        self._active_writers = 0
        self.concurrent_write_detected = False

    def write(self, s: str) -> int:
        with self._state_lock:
            self._active_writers += 1
            if self._active_writers > 1:
                self.concurrent_write_detected = True
        try:
            time.sleep(0.005)
            return super().write(s)
        finally:
            with self._state_lock:
                self._active_writers -= 1


class _NonTruncatableStringIO(io.StringIO):
    def __init__(self, *, fail_restore_to: int | None = None) -> None:
        super().__init__()
        self._fail_restore_to = fail_restore_to

    def seekable(self) -> bool:
        return True

    def seek(self, cookie: int, whence: int = io.SEEK_SET) -> int:
        if (
            self._fail_restore_to is not None
            and whence == io.SEEK_SET
            and cookie == self._fail_restore_to
        ):
            raise OSError("cannot restore")
        return super().seek(cookie, whence)

    def truncate(self, size=None) -> int:
        raise io.UnsupportedOperation("truncate unsupported")


class _BlockingFirstWriteStringIO(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self._armed = False
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.done = threading.Event()

    def arm(self) -> None:
        self._armed = True

    def write(self, s: str) -> int:
        written = super().write(s)
        if self._armed:
            self._armed = False
            self.blocked.set()
            self.release.wait(timeout=3.0)
            self.done.set()
        return written


def _wait_until(predicate, timeout: float = 2.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _make_child_script(
    ready_path: Path,
    stop_gate: Path,
    *,
    offline_out: tuple[str, ...] = (),
    offline_err: tuple[str, ...] = (),
    online_out: tuple[str, ...] = (),
    online_err: tuple[str, ...] = (),
    late_offline: tuple[Path, Path, str] | None = None,
) -> str:
    lines = [
        "import os, subprocess, sys, time",
        "from pathlib import Path",
        'if os.environ.get("HF_HUB_OFFLINE") == "1":',
        *[f"    print({m!r}, flush=True)" for m in offline_out],
        *[f"    print({m!r}, file=sys.stderr, flush=True)" for m in offline_err],
    ]
    if late_offline is not None:
        gate, done, msg = late_offline
        grandchild = (
            "import time; from pathlib import Path; "
            f"d=time.monotonic()+3.0\n"
            f"while time.monotonic()<d and not Path({str(gate)!r}).exists(): time.sleep(0.01)\n"
            f"print({msg!r}, flush=True); Path({str(done)!r}).touch()\n"
        )
        lines.append(
            f"    subprocess.Popen([sys.executable, '-u', '-c', {grandchild!r}], "
            "stdout=None, stderr=None, close_fds=False)"
        )
    lines.append("    sys.exit(1)")
    if late_offline is not None:
        gate, done, _ = late_offline
        lines.append(
            f"Path({str(gate)!r}).touch(); d=time.monotonic()+3.0\n"
            f"while time.monotonic()<d and not Path({str(done)!r}).exists(): time.sleep(0.01)"
        )
    lines.extend(
        [
            *[f"print({m!r}, flush=True)" for m in online_out],
            *[f"print({m!r}, file=sys.stderr, flush=True)" for m in online_err],
            f"Path({str(ready_path)!r}).touch(); d=time.monotonic()+5.0",
            f"while time.monotonic()<d and not Path({str(stop_gate)!r}).exists(): time.sleep(0.01)",
        ]
    )
    return "\n".join(lines) + "\n"


def _fast_wait_for_health(ready_path: Path):
    def _wait(proc, base_url, api_key, timeout_duration):
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if (rc := proc.poll()) is not None:
                return False, f"Server process exited with code {rc}"
            if ready_path.exists():
                return True, None
            time.sleep(0.01)
        return False, "Server failed to start within the timeout period"

    return _wait


class TestPopenLaunchServerRetryLogs(CustomTestCase):
    def _run_retry(
        self,
        tmp_dir: Path,
        return_stdout_stderr: tuple,
        *,
        drain_timeout: float | None = None,
        **script_kwargs,
    ):
        marker_path = tmp_dir / "offline_marker"
        ready_path = tmp_dir / "online_ready"
        stop_gate = tmp_dir / "stop_gate"
        child_script = _make_child_script(ready_path, stop_gate, **script_kwargs)
        console_out, console_err = _LockedStringIO(), _LockedStringIO()
        orig_popen = subprocess.Popen

        def _fake_enable_offline(model, env, other_args):
            env["HF_HUB_OFFLINE"] = "1"
            marker_path.write_text("cached", encoding="utf-8")
            return str(marker_path)

        ctx_timeout = (
            patch.object(
                test_utils, "_OUTPUT_DRAIN_JOIN_TIMEOUT_S", drain_timeout, create=True
            )
            if drain_timeout is not None
            else patch.dict(os.environ, {}, clear=False)
        )
        proc = None
        try:
            with (
                ctx_timeout,
                patch("sglang.utils.is_in_ci", return_value=True),
                patch.object(test_utils, "auto_config_device", return_value="cpu"),
                patch.object(
                    test_utils,
                    "_try_enable_offline_mode_if_cache_complete",
                    side_effect=_fake_enable_offline,
                ),
                patch.object(
                    test_utils.subprocess,
                    "Popen",
                    side_effect=lambda cmd, *a, **kw: orig_popen(
                        [sys.executable, "-u", "-c", child_script], *a, **kw
                    ),
                ),
                patch.object(
                    test_utils,
                    "_wait_for_server_health",
                    side_effect=_fast_wait_for_health(ready_path),
                ),
                patch.object(sys, "stdout", console_out),
                patch.object(sys, "stderr", console_err),
            ):
                proc = popen_launch_server(
                    "dummy-model",
                    "http://127.0.0.1:30000",
                    timeout=5,
                    return_stdout_stderr=return_stdout_stderr,
                )
        finally:
            if proc is not None:
                stop_gate.touch()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        return marker_path, console_out, console_err

    def test_offline_failure_rewinds_write_and_append_files_preserving_prefixes_and_console(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_path, err_path = tmp_dir / "server.out", tmp_dir / "server.err"
            err_path.write_text("ERR_HEADER\n", encoding="utf-8")
            with (
                open(out_path, "w+", encoding="utf-8") as out_file,
                open(err_path, "a+", encoding="utf-8") as err_file,
            ):
                out_file.write("HEADER: khởi tạo\n")
                out_file.flush()
                err_file.seek(0)
                marker_path, console_out, console_err = self._run_retry(
                    tmp_dir,
                    (out_file, err_file),
                    offline_out=("Prebuilt capture state: 0, 1", "offline crash"),
                    offline_err=("offline stderr",),
                    online_out=("Prebuilt capture state: 0, 1", "online ready"),
                    online_err=("online stderr",),
                )
                self.assertTrue(
                    _wait_until(
                        lambda: (
                            "online ready\n" in out_path.read_text(encoding="utf-8")
                            and "online stderr\n"
                            in err_path.read_text(encoding="utf-8")
                            and "offline crash\n" in console_out.getvalue()
                            and "online ready\n" in console_out.getvalue()
                            and "offline stderr\n" in console_err.getvalue()
                            and "online stderr\n" in console_err.getvalue()
                        )
                    )
                )
            out_text = out_path.read_text(encoding="utf-8")
            self.assertEqual(
                out_text,
                "HEADER: khởi tạo\nPrebuilt capture state: 0, 1\nonline ready\n",
            )
            self.assertEqual(out_text.count("Prebuilt capture state: 0, 1"), 1)
            self.assertEqual(
                err_path.read_text(encoding="utf-8"), "ERR_HEADER\nonline stderr\n"
            )
            self.assertFalse(marker_path.exists())

    def test_shared_single_sink_serializes_writes_and_rewinds_once_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared_buf = _ConcurrencyDetectingStringIO()
            shared_buf.write("PREFIX\n")
            self._run_retry(
                Path(tmp),
                (shared_buf, shared_buf),
                offline_out=("offline out",),
                offline_err=("offline err",),
                online_out=("online out",),
                online_err=("online err",),
            )
            self.assertTrue(
                _wait_until(
                    lambda: (
                        "online out\n" in shared_buf.getvalue()
                        and "online err\n" in shared_buf.getvalue()
                    )
                )
            )
            text = shared_buf.getvalue()
            self.assertFalse(shared_buf.concurrent_write_detected)
            self.assertTrue(text.startswith("PREFIX\n"), repr(text))
            self.assertNotIn("offline out", text)
            self.assertNotIn("offline err", text)

    def test_orphaned_grandchild_late_pipe_write_is_fenced_from_capture_sink(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_buf = _LockedStringIO()
            out_buf.write("HEADER\n")
            _, console_out, _ = self._run_retry(
                tmp_dir,
                (out_buf, _LockedStringIO()),
                drain_timeout=0.05,
                offline_out=("early offline",),
                online_out=("online ok",),
                late_offline=(
                    tmp_dir / "release_gate",
                    tmp_dir / "grandchild_done",
                    "late offline",
                ),
            )
            self.assertTrue(
                _wait_until(
                    lambda: (
                        "late offline\n" in console_out.getvalue()
                        and "online ok\n" in out_buf.getvalue()
                    )
                )
            )
            self.assertEqual(out_buf.getvalue(), "HEADER\nonline ok\n")

    def test_non_truncatable_sink_restores_cursor_and_surfaces_restoration_failure(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            out_buf = _NonTruncatableStringIO()
            out_buf.write("HEADER\n")
            self._run_retry(
                Path(tmp),
                (out_buf, io.StringIO()),
                offline_out=("offline very long diagnostic line",),
                online_out=("online short",),
            )
            self.assertTrue(_wait_until(lambda: "online short\n" in out_buf.getvalue()))
            self.assertEqual(
                out_buf.getvalue(),
                "HEADER\noffline very long diagnostic line\nonline short\n",
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_sink = _NonTruncatableStringIO(fail_restore_to=len("HEADER\noffline\n"))
            bad_sink.write("HEADER\n")
            with self.assertRaisesRegex(OSError, "cannot restore"):
                self._run_retry(
                    tmp_dir,
                    (bad_sink, io.StringIO()),
                    offline_out=("offline",),
                    online_out=("online",),
                )
            self.assertFalse((tmp_dir / "offline_marker").exists())

    def test_blocked_offline_sink_writer_does_not_stall_online_retry_console(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_buf = _BlockingFirstWriteStringIO()
            out_buf.write("HEADER\n")
            out_buf.arm()
            try:
                start = time.monotonic()
                _, console_out, _ = self._run_retry(
                    Path(tmp),
                    (out_buf, _LockedStringIO()),
                    drain_timeout=0.05,
                    offline_out=("offline blocked",),
                    online_out=("online ready", "x" * 1024),
                )
                elapsed = time.monotonic() - start
                self.assertTrue(out_buf.blocked.is_set())
                self.assertTrue(
                    _wait_until(lambda: "online ready\n" in console_out.getvalue())
                )
                self.assertLess(elapsed, 2.0)
                self.assertEqual(out_buf.getvalue(), "HEADER\noffline blocked\n")
            finally:
                out_buf.release.set()
                if out_buf.blocked.is_set():
                    self.assertTrue(out_buf.done.wait(timeout=2.0))


if __name__ == "__main__":
    unittest.main()
