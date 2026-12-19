"""The `--crash-dump-folder` pickle: the Python TokenizerManager and the Rust
server's scheduler write the same file, which the dump readers load."""

import dataclasses
import functools
import glob
import importlib.util
import json
import os
import pickle
import signal
import sys
import tempfile
import threading
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler as scheduler_module  # noqa: E402
from sglang.srt.managers import tokenizer_manager as tokenizer_module  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.observability import request_dump as crash_dump_module  # noqa: E402
from sglang.srt.observability.request_dump import (  # noqa: E402
    CrashDumpGrace,
    wait_for_crash_dumps,
    write_crash_dump,
)
from sglang.srt.runtime_context import create_context, use_context  # noqa: E402
from sglang.srt.rust_server import server as server_module  # noqa: E402
from sglang.srt.rust_server.server import RustServer  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.utils.serialization import safe_pickle_load  # noqa: E402
from sglang.srt.utils.watchdog import WatchdogRaw  # noqa: E402

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

_SGLANG_DIR = os.path.join(os.path.dirname(__file__), *[os.pardir] * 4)


def _load_script(*path: str):
    """A dump reader that lives outside the package, imported from its file."""
    spec = importlib.util.spec_from_file_location(
        path[-1].removesuffix(".py"), os.path.join(_SGLANG_DIR, *path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_incident_tool():
    return _load_script(
        ".agents",
        "skills",
        "sglang-prod-incident-triage",
        "scripts",
        "incident_artifact_tool.py",
    )


def _request(rid: str) -> GenerateReqInput:
    obj = GenerateReqInput(
        rid=rid, text="Hello", sampling_params={"max_new_tokens": 4, "stop": ["\n"]}
    )
    obj.normalize_batch_and_arguments()
    return obj


def _out(rid: str) -> dict:
    return {
        "text": " world",
        "output_ids": [11, 12],
        "meta_info": {"id": rid, "prompt_tokens": 3, "completion_tokens": 2},
    }


def _load_only_dump(folder: str) -> tuple:
    (path,) = glob.glob(os.path.join(folder, "*", "crash_dump_*.pkl"))
    with open(path, "rb") as f:
        return path, pickle.load(f)


# Every secret a dump must not carry. The watermark keys have no flag; the
# command line spells the others as argparse accepts them.
_SECRETS = {
    "api_key": "api-secret",
    "admin_api_key": "admin-secret",
    "ssl_keyfile_password": "ssl-secret",
    "hicache_storage_backend_extra_config": '{"secret_key": "s3-secret"}',
    "watermark_key": "abcdef0123456789",
    "watermark_key_b": "0123456789abcdef",
}
_SECRET_ARGV = (
    "launch_server",
    "--api-key",
    "api-secret",
    "--admin-api-ke=admin-secret",
    "--ssl-keyfile-password",
    "ssl-secret",
)


def _assert_secrets_redacted(test: CustomTestCase, path: str, dump: dict):
    with open(path, "rb") as f:
        dumped = f.read()
    for secret in _SECRETS.values():
        test.assertNotIn(secret.encode(), dumped)
    for name in _SECRETS:
        test.assertEqual(dump["server_args"][name], "<redacted>")
        test.assertEqual(dump["resolved_config"][name], "<redacted>")
    test.assertEqual(
        dump["launch_command"],
        "launch_server --api-key <redacted> --admin-api-ke=<redacted> "
        "--ssl-keyfile-password <redacted>",
    )


class TestTokenizerManagerCrashDump(CustomTestCase):
    def setUp(self):
        super().setUp()
        # The TokenizerManager is the Python server's, and Rust-server mode
        # refuses --ssl-keyfile-password at resolution, so pin the mode against
        # an inherited SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def test_cuda_coredump_only_runs_on_cuda(self):
        for is_cuda, enable_pyspy, expected_waits in (
            (False, False, []),
            (False, True, [5]),
            (True, False, [5, 60]),
        ):
            tm = SimpleNamespace(crash_dump_folder=None, crash_dump_performed=False)
            with (
                self.subTest(is_cuda=is_cuda, enable_pyspy=enable_pyspy),
                envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH.override(True),
                envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS.override(60),
                envs.SGLANG_PYSPY_DUMP_BEFORE_CRASH.override(enable_pyspy),
                patch.object(
                    tokenizer_module.current_platform, "is_cuda", return_value=is_cuda
                ),
                patch.object(
                    tokenizer_module, "collect_scheduler_processes", return_value=[123]
                ),
                patch.object(
                    tokenizer_module, "trigger_cuda_user_coredump"
                ) as coredump,
                patch.object(tokenizer_module, "pyspy_dump_schedulers") as pyspy,
                patch.object(tokenizer_module.time, "sleep") as sleep,
            ):
                TokenizerManager.dump_requests_before_crash(tm)
                self.assertEqual(coredump.call_count, int(is_cuda))
                self.assertEqual(pyspy.call_count, int(enable_pyspy))
                self.assertEqual(
                    [call.args[0] for call in sleep.call_args_list], expected_waits
                )

    def test_cuda_coredump_wait_skipped_when_not_triggered(self):
        for triggered, expected_waits in ((False, [5]), (True, [5, 60])):
            tm = SimpleNamespace(crash_dump_folder=None, crash_dump_performed=False)
            with (
                self.subTest(triggered=triggered),
                envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH.override(True),
                envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS.override(60),
                envs.SGLANG_PYSPY_DUMP_BEFORE_CRASH.override(False),
                patch.object(
                    tokenizer_module.current_platform, "is_cuda", return_value=True
                ),
                patch.object(
                    tokenizer_module, "collect_scheduler_processes", return_value=[123]
                ),
                patch.object(
                    tokenizer_module,
                    "trigger_cuda_user_coredump",
                    return_value=triggered,
                ) as coredump,
                patch.object(tokenizer_module.time, "sleep") as sleep,
            ):
                TokenizerManager.dump_requests_before_crash(tm)
                coredump.assert_called_once_with(scheduler_only=True)
                self.assertEqual(
                    [call.args[0] for call in sleep.call_args_list], expected_waits
                )

    def test_trigger_cuda_user_coredump_return_value(self):
        from sglang.srt.utils import cudacore_pyspy_dump_utils as dump_utils

        fake_proc = SimpleNamespace(pid=999999)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(dump_utils, "collect_scheduler_processes", return_value=[]),
        ):
            os.environ.pop("CUDA_ENABLE_USER_TRIGGERED_COREDUMP", None)
            self.assertFalse(dump_utils.trigger_cuda_user_coredump(scheduler_only=True))

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(
                dump_utils, "collect_scheduler_processes", return_value=[fake_proc]
            ),
            patch.object(
                dump_utils,
                "_resolve_cuda_coredump_pipe_path",
                return_value="/nonexistent/cuda_coredump_pipe_test",
            ),
        ):
            os.environ.pop("CUDA_ENABLE_USER_TRIGGERED_COREDUMP", None)
            self.assertFalse(dump_utils.trigger_cuda_user_coredump(scheduler_only=True))

        with tempfile.TemporaryDirectory() as tmpdir:
            pipe_path = os.path.join(tmpdir, "cuda_coredump_pipe")
            os.mkfifo(pipe_path)
            reader_fd = os.open(pipe_path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                with (
                    patch.dict(
                        os.environ,
                        {"CUDA_ENABLE_USER_TRIGGERED_COREDUMP": "1"},
                        clear=False,
                    ),
                    patch.object(
                        dump_utils,
                        "collect_scheduler_processes",
                        return_value=[fake_proc],
                    ),
                    patch.object(
                        dump_utils,
                        "_resolve_cuda_coredump_pipe_path",
                        return_value=pipe_path,
                    ),
                ):
                    self.assertTrue(
                        dump_utils.trigger_cuda_user_coredump(scheduler_only=True)
                    )
                self.assertEqual(os.read(reader_fd, 16), b"1")
            finally:
                os.close(reader_fd)

    def test_secrets_redacted_whatever_the_writer_passes(self):
        """`write_crash_dump` redacts on its own, so the dump carries no
        secret even when the writer passes the server args unredacted, as a
        dict or as the record."""
        server_args = ServerArgs(model_path="dummy", **_SECRETS)
        finished = (_request("done"), _out("done"), 100.0, 101.5)
        for passed in (server_args.resolved_dict(), server_args):
            tm = SimpleNamespace(
                crash_dump_folder=None,
                crash_dump_performed=False,
                crash_dump_request_list=deque([(finished[3], pickle.dumps(finished))]),
                rid_to_state={},
                server_args=server_args,
                _server_args_for_dump=lambda: passed,
                _dump_config_snapshot=server_args.resolved_dict,
            )
            context = create_context(server_args, role="test")
            # A runtime HiCache attach logs its config among the config updates.
            context.override(
                "tokenizer.attach_hicache",
                hicache_storage_backend_extra_config=_SECRETS[
                    "hicache_storage_backend_extra_config"
                ],
            )
            with (
                self.subTest(type(passed).__name__),
                tempfile.TemporaryDirectory() as folder,
                use_context(context),
                patch.object(sys, "argv", list(_SECRET_ARGV)),
                envs.SGLANG_PYSPY_DUMP_BEFORE_CRASH.override(False),
                envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH.override(False),
            ):
                tm.crash_dump_folder = folder
                TokenizerManager.dump_requests_before_crash(tm, hostname="host")
                _assert_secrets_redacted(self, *_load_only_dump(folder))


# The `Server.crash_dump_snapshot()` JSON the Rust server returns
# (rust/sglang-server/src/api_server/core/request_log.rs).
_SINGLE_BODY = {
    "rid": "single",
    "text": "Hello",
    "sampling_params": {"max_new_tokens": 4},
    "stream": True,
}
_BATCH_BODY = {
    "rid": ["b0", "b1"],
    "input_ids": [[1, 2], [3, 4, 5]],
    "sampling_params": {"temperature": 0.0},
}
# A request the Rust server built itself (an OpenAI route), in Python's
# field names; its rid is a minted one.
_TYPED_FIELDS = {
    "rid": "typed",
    "text": "chat prompt",
    "input_ids": None,
    "sampling_params": {"max_new_tokens": 8, "temperature": 0.5},
    "return_logprob": False,
    "stream": False,
}
# Each body once, however many items of a batch name it.
_SNAPSHOT = {
    "bodies": {
        "0": _SINGLE_BODY,
        "1": _BATCH_BODY,
        "2": _TYPED_FIELDS,
        "3": {"input_ids": [7, 8]},
    },
    "finished": [
        {
            "body": 0,
            "batch_index": None,
            "rid": "single",
            "out": _out("single"),
            "created_time": 10.0,
            "finished_time": 11.0,
        },
        {
            "body": 1,
            "batch_index": 1,
            "rid": "b1",
            "out": _out("b1"),
            "created_time": 12.0,
            "finished_time": 13.0,
        },
        {
            "body": 2,
            "batch_index": None,
            "rid": "typed",
            "out": _out("typed"),
            "created_time": 14.0,
            "finished_time": 15.0,
        },
    ],
    "unfinished": [
        {
            "body": 1,
            "batch_index": 0,
            "rid": "b0",
            "out": {},
            "created_time": 12.0,
            "finished_time": 17.0,
        },
        {
            "body": 3,
            "batch_index": None,
            "rid": "minted",
            "out": {"output_ids": [9]},
            "created_time": 16.0,
            "finished_time": 17.0,
        },
    ],
}


class _Panic(BaseException):
    """What a Rust panic surfaces as in Python (pyo3's `PanicException`)."""


def _rust_server(snapshot: dict) -> RustServer:
    server = RustServer(
        server=SimpleNamespace(
            crash_dump_snapshot=lambda: json.dumps(snapshot),
            flush_request_log=lambda: None,
        ),
        http_port=0,
    )
    # Picklable, as a real `ServerArgs` is, and allowed by `safe_pickle_load`.
    server.server_args = SimpleNamespace(
        watermark_config=None, resolved_dict=functools.partial(dict, model_path="m")
    )
    return server


class TestRustServerCrashDump(CustomTestCase):
    def _dump(self, server: RustServer, folder: str, argv=("launch_server",)):
        with (
            patch.object(
                server_module,
                "get_observability",
                return_value=SimpleNamespace(crash_dump_folder=folder),
            ),
            patch.object(
                server_module,
                "get_context",
                return_value=SimpleNamespace(
                    resolved_server_args_dict=lambda base: {**base, "resolved": True}
                ),
            ),
            patch.object(sys, "argv", list(argv)),
        ):
            server.dump_requests_before_crash()
            # Once per process: the watchdog may follow the exception path.
            server.dump_requests_before_crash()

    def test_secrets_redacted(self):
        """The dump carries no secret, as Python's does. Rust mode refuses
        `--enable-watermark`, but the Python API takes a server key without
        it and validation then skips the key."""
        # Rust-server mode refuses --ssl-keyfile-password at resolution, and
        # the dump path under test does not read the mode, so resolve the
        # record against the Python mode.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
        server_args = ServerArgs(model_path="dummy", **_SECRETS)
        server = _rust_server(_SNAPSHOT)
        server.server_args = server_args
        with tempfile.TemporaryDirectory() as folder:
            with use_context(create_context(server_args, role="test")):
                self._dump(server, folder, argv=_SECRET_ARGV)
            _assert_secrets_redacted(self, *_load_only_dump(folder))

    def test_incident_reader_rejects_unregistered_metadata(self):
        """An unknown object inside a valid dump must not be reconstructed."""
        triage = _load_incident_tool()
        with tempfile.TemporaryDirectory() as folder:
            path = triage.Path(folder) / "dump.pkl"
            path.write_bytes(pickle.dumps({"requests": [], "metadata": object()}))
            with self.assertRaisesRegex(RuntimeError, "Blocked unsafe global"):
                triage.load_dump_payload(path)

    def test_dump_loads_with_the_readers(self):
        """`safe_pickle_load`, the replay script and the incident triage tool
        all read the file."""
        replay = _load_script("scripts", "playground", "replay_request_dump.py")
        triage = _load_incident_tool()
        with tempfile.TemporaryDirectory() as folder:
            self._dump(_rust_server(_SNAPSHOT), folder)
            path, _ = _load_only_dump(folder)
            with open(path, "rb") as f:
                self.assertEqual(len(safe_pickle_load(f)["requests"]), 5)
            records = replay.read_records([path])
            summary = triage.summarize_dump_file(
                triage.Path(path), max_requests=10, preview_chars=40
            )
        self.assertEqual(
            [dataclasses.asdict(req)["rid"] for req, *_ in records],
            ["single", "b1", "typed", "b0", "minted"],
        )
        self.assertIn("Requests: 5", summary)
        self.assertIn("rid=single stream=True", summary)

    def test_a_failed_dump_does_not_raise(self):
        """The dump runs on a crash path: even a Rust panic must not stop the
        scheduler from reporting its failure."""

        def panic():
            raise _Panic("snapshot panicked")

        server = _rust_server(_SNAPSHOT)
        server.server.crash_dump_snapshot = panic
        with tempfile.TemporaryDirectory() as folder:
            self._dump(server, folder)
            self.assertEqual([f for _, _, files in os.walk(folder) for f in files], [])

    def test_a_stalled_dump_does_not_hold_back_sigquit(self):
        """A snapshot that never returns must not keep the scheduler from
        sending the SIGQUIT that starts the main process's grace period."""
        release = threading.Event()

        def stalled_snapshot():
            release.wait()
            return json.dumps({"bodies": {}, "finished": [], "unfinished": []})

        server = _rust_server(_SNAPSHOT)
        server.server.crash_dump_snapshot = stalled_snapshot
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(server_module, "CRASH_DUMP_GRACE_SECS", 0.05),
        ):
            caller = threading.Thread(target=self._dump, args=(server, folder))
            caller.start()
            caller.join(5)
            returned = not caller.is_alive()
            release.set()
            caller.join()
            for thread in threading.enumerate():
                if thread.name == "crash-dump":
                    thread.join()
        self.assertTrue(returned)

    def test_no_partial_file(self):
        """A dump that cannot be written leaves no file behind, partial or
        temporary, for the readers to trip on."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Exception):
                write_crash_dump(
                    folder,
                    "host-a",
                    [(lambda: None, {}, 0.0, 0.0)],  # never pickles
                    server_args=None,
                    resolved_config=None,
                    watermark_config=None,
                )
            self.assertEqual(os.listdir(os.path.join(folder, "host-a")), [])

    def test_marker_held_while_writing(self):
        """The main process waits on the marker this process holds while it
        writes, and it is gone once the dump is in place."""
        seen = []
        real_write = server_module.write_crash_dump

        def write(folder, hostname, *args, **kwargs):
            seen.append(os.listdir(os.path.join(folder, hostname)))
            return real_write(folder, hostname, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(server_module, "write_crash_dump", side_effect=write):
                self._dump(_rust_server(_SNAPSHOT), folder)
            path, _ = _load_only_dump(folder)
            (host,) = os.listdir(folder)
            self.assertEqual(
                os.listdir(os.path.join(folder, host)), [os.path.basename(path)]
            )
        self.assertEqual(seen, [[f".dumping.{os.getpid()}"]])


class TestCrashDumpTriggers(CustomTestCase):
    def test_scheduler_exception_dumps_before_sigquit(self):
        """A scheduler that raises writes the Rust server's dump before it
        asks the parent to kill the process tree."""
        calls = []
        scheduler = MagicMock()
        scheduler.run_event_loop.side_effect = RuntimeError("boom")
        scheduler.dump_requests_before_crash.side_effect = lambda: calls.append("dump")
        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: calls.append(sig)
        with (
            patch.multiple(
                scheduler_module,
                load_plugins=MagicMock(),
                publish=MagicMock(),
                spawn_world_rank=MagicMock(),
                configure_scheduler_process=MagicMock(),
                get_observability=MagicMock(
                    return_value=SimpleNamespace(enable_trace=False)
                ),
                Scheduler=MagicMock(return_value=scheduler),
            ),
            patch.object(scheduler_module.psutil, "Process") as process,
        ):
            process.return_value.parent.return_value = parent
            with self.assertRaises(SystemExit) as exited:
                scheduler_module.run_scheduler_process(
                    server_args=MagicMock(),
                    port_args=MagicMock(),
                    gpu_id=0,
                    tp_rank=0,
                    pp_rank=0,
                    dp_rank=None,
                    pipe_writer=MagicMock(),
                )
        self.assertEqual(calls, ["dump", signal.SIGQUIT])
        # A crash must not exit 0, which SubprocessWatchdog reads as a clean shutdown.
        self.assertEqual(exited.exception.code, 1)

    def test_watchdog_timeout_dumps_before_sigquit(self):
        """The watchdog's own thread writes the dump on a timeout, then still
        asks the parent to kill the tree when the dump fails."""
        real_sleep = time.sleep
        calls = []
        signalled = threading.Event()

        def before_crash():
            calls.append("dump")
            raise _Panic("dump failed")

        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: (
            calls.append(sig),
            signalled.set(),
        )
        active = [True]
        with (
            patch("sglang.srt.utils.watchdog.pyspy_dump_schedulers"),
            patch("sglang.srt.utils.watchdog.psutil.Process") as process,
            patch("sglang.srt.utils.watchdog.time.sleep", lambda s: real_sleep(0.001)),
        ):
            process.return_value.parent.return_value = parent
            WatchdogRaw(
                debug_name="test",
                get_counter=lambda: 0,
                is_active=lambda: active[0],
                watchdog_timeout=0.01,
                before_crash=before_crash,
            )
            self.assertTrue(signalled.wait(10))
            active[0] = False
        self.assertEqual(calls[:2], ["dump", signal.SIGQUIT])


class TestCrashDumpGrace(CustomTestCase):
    """Rust mode's main process waits for a dump under way (its writer holds a
    marker) before a child's SIGQUIT kills the tree, and does not wait when
    no dump is being written."""

    def _wait(self, folder, pids, **kwargs):
        start = time.monotonic()
        reason = wait_for_crash_dumps(
            folder, "host-a", pids, poll_interval=0.01, **kwargs
        )
        return reason, time.monotonic() - start

    def test_first_sigquit_waits_then_the_old_handler_kills_on_the_main_thread(self):
        """After the wait the grace signals the process again, and that
        SIGQUIT runs the handler it replaced; reports during the wait start
        nothing new."""
        previous = MagicMock()
        resignalled = threading.Event()
        release = threading.Event()
        waits = []

        def before_wait():
            waits.append(1)
            release.wait(10)

        with tempfile.TemporaryDirectory() as folder:
            grace = CrashDumpGrace(
                folder, [], previous=previous, before_wait=before_wait
            )
            with patch.object(
                crash_dump_module.os,
                "kill",
                side_effect=lambda pid, sig: resignalled.set(),
            ) as kill:
                grace.handle_sigquit(signal.SIGQUIT, None)
                grace.handle_sigquit(signal.SIGQUIT, None)  # while waiting
                release.set()
                self.assertTrue(resignalled.wait(10))
            kill.assert_called_once_with(os.getpid(), signal.SIGQUIT)
            previous.assert_not_called()
            grace.handle_sigquit(signal.SIGQUIT, None)
        previous.assert_called_once_with(signal.SIGQUIT, None)
        self.assertEqual(waits, [1])


if __name__ == "__main__":
    unittest.main()
