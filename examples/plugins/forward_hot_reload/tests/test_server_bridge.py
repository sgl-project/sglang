"""Local launch_server controls must preserve the Engine RPC and idle contracts."""

import asyncio
import errno
import hashlib
import io
import json
import os
import socket
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
import sglang_forward_hot_reload as plugin
from sglang_forward_hot_reload import forward_hot_reload as fhr
from sglang_forward_hot_reload.__main__ import main
from sglang_forward_hot_reload.server_bridge import _bridge, _on_global_state

from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_decode, msgpack_encode


class Manager:
    tokenizer_ipc_name = None

    def __init__(self):
        self.busy = False
        self.requests = []

    async def collective_rpc(self, request):
        request = msgpack_decode(msgpack_encode(request))
        self.requests.append(request)
        if self.busy:
            self.busy = False
            return RpcReqOutput(success=False, message=plugin.BUSY_REFUSAL)
        params = request.parameters
        report = Path(params["status_dir"]) / "rank-0.json"
        report.write_text(json.dumps({"method": request.method, **params}))
        return RpcReqOutput(success=True, message="")


class TestBridge(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "admin.sock"
        self.manager = Manager()
        self.client = plugin.HotReloadClient.from_socket(self.path)

    async def test_idle_connection_cannot_dispatch_after_shutdown(self):
        async with _bridge(self.manager, self.path):
            reader, writer = await asyncio.open_unix_connection(self.path)
            # Complete a second request so the first connection has been accepted.
            await asyncio.to_thread(plugin.restore_forward, self.client)
        try:
            with suppress(ConnectionError):
                writer.write(b'{"method":"plugin_restore_forward","parameters":{}}\n')
                await writer.drain()
                self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()
        self.assertEqual(len(self.manager.requests), 1)

    async def test_disconnect_before_reply_is_quiet(self):
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        errors = []
        loop = asyncio.get_running_loop()
        self.addCleanup(loop.set_exception_handler, loop.get_exception_handler())
        loop.set_exception_handler(lambda _, context: errors.append(context))

        async def dispatch(request):
            started.set()
            await release.wait()
            finished.set()
            return RpcReqOutput(success=True, message="")

        self.manager.collective_rpc = dispatch
        async with _bridge(self.manager, self.path):
            _, writer = await asyncio.open_unix_connection(self.path)
            writer.write(b'{"method":"plugin_restore_forward","parameters":{}}\n')
            await asyncio.wait_for(started.wait(), 1)
            writer.close()
            await writer.wait_closed()
            release.set()
            await asyncio.wait_for(finished.wait(), 1)
            await asyncio.sleep(0)
        self.assertEqual(errors, [])

    async def test_shutdown_waits_for_dispatched_rpc(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def dispatch(request):
            started.set()
            await release.wait()
            return RpcReqOutput(success=True, message="drained")

        self.manager.collective_rpc = dispatch
        async with _bridge(self.manager, self.path):
            reader, writer = await asyncio.open_unix_connection(self.path)
            writer.write(b'{"method":"plugin_restore_forward","parameters":{}}\n')
            await asyncio.wait_for(started.wait(), 1)
            asyncio.get_running_loop().call_soon(release.set)
        try:
            self.assertTrue(release.is_set())
            response = json.loads(await asyncio.wait_for(reader.readline(), 1))
            self.assertEqual(response, {"success": True, "message": "drained"})
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_socket_timeout_and_cli_error(self):
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(self.path))
            listener.listen()
            client = plugin.HotReloadClient.from_socket(self.path, timeout_s=0.05)
            with self.assertRaises(TimeoutError):
                await asyncio.to_thread(plugin.restore_forward, client)
            with (
                redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit) as failure,
            ):
                await asyncio.to_thread(
                    main, ["restore", "--socket", str(self.path), "--timeout-s", "0.05"]
                )
            self.assertNotEqual(failure.exception.code, 0)
            self.assertIn("timed out", error.getvalue())
            self.assertNotIn("Traceback", error.getvalue())

    async def test_only_plugin_methods_and_scalar_parameters_reach_ipc(self):
        async with _bridge(self.manager, self.path):
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
            for method, params in [
                ("save_remote_model", {}),
                ("plugin_set_recapture_shapes", {"decode_bs": [1, 8]}),
            ]:
                with self.assertRaises(RuntimeError):
                    await asyncio.to_thread(
                        self.client.collective_rpc, method, **params
                    )
            self.assertEqual(self.manager.requests, [])
        self.assertFalse(self.path.exists())

    async def test_stale_socket_live_listener_and_replacement(self):
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(self.path))
        async with _bridge(self.manager, self.path):
            with self.assertRaises(OSError) as conflict:
                async with _bridge(Manager(), self.path):
                    self.fail("replaced a live listener")
            self.assertEqual(conflict.exception.errno, errno.EADDRINUSE)
            await asyncio.to_thread(plugin.restore_forward, self.client)
            self.assertEqual(len(self.manager.requests), 1)
            self.path.unlink()
            self.path.write_text("replacement")
        with self.assertRaises(FileExistsError):
            async with _bridge(self.manager, self.path):
                self.fail("overwrote a regular file")
        self.assertEqual(self.path.read_text(), "replacement")

    async def test_reject_shared_directory(self):
        self.path.parent.chmod(0o755)
        with self.assertRaises(PermissionError):
            async with _bridge(self.manager, self.path):
                self.fail("exposed socket in a shared directory")

    async def test_shutdown_leaves_rebound_socket_intact(self):
        with socket.socket(socket.AF_UNIX) as replacement:
            async with _bridge(self.manager, self.path):
                self.path.unlink()
                replacement.bind(str(self.path))
                replacement.listen()
                bound = self.path.lstat()
            self.assertTrue(os.path.samestat(bound, self.path.lstat()))

    async def test_multi_tokenizer_worker_skips_bridge_without_starting_a_task(self):
        from sglang.srt.entrypoints.http_server import app
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        manager = Mock(spec=TokenizerManager, tokenizer_ipc_name="worker")
        lifespan = app.router.lifespan_context
        tasks = asyncio.all_tasks()
        with (
            patch.dict(os.environ, {plugin.SOCKET_ENV: str(self.path)}),
            self.assertLogs(plugin.logger, level="WARNING") as logs,
        ):
            _on_global_state(None, SimpleNamespace(tokenizer_manager=manager))
        self.assertIn("--tokenizer-worker-num 1", logs.output[0])
        self.assertEqual(asyncio.all_tasks(), tasks)
        self.assertIs(app.router.lifespan_context, lifespan)
        self.assertFalse(self.path.exists())

    async def test_cli_round_trip_and_busy_retry(self):
        candidate = self.path.with_suffix(".py")
        candidate.write_text("def make_forward(orig): return orig")

        def command(name, *options):
            with redirect_stdout(io.StringIO()) as output:
                main([name, "--socket", str(self.path), *options])
            return json.loads(output.getvalue())

        async with _bridge(self.manager, self.path):
            shapes = await asyncio.to_thread(
                command, "shapes", "--decode-bs", "1,8,32", "--prefill-tokens", "64,128"
            )
            self.assertEqual(json.loads(shapes["decode_bs"]), [1, 8, 32])
            self.assertEqual(json.loads(shapes["prefill_tokens"]), [64, 128])
            self.manager.busy = True
            reload = await asyncio.to_thread(
                command,
                "reload",
                str(candidate),
                "--prefill-graphs",
                "--build-timeout-s",
                "12.5",
            )
            self.assertEqual(
                reload["sha256"], hashlib.sha256(candidate.read_bytes()).hexdigest()
            )
            self.assertTrue(reload["prefill_graphs"])
            self.assertEqual(reload["build_timeout_s"], 12.5)
            restore = await asyncio.to_thread(command, "restore")
            self.assertEqual(restore["method"], "plugin_restore_forward")
            self.assertEqual(
                [request.method for request in self.manager.requests],
                [
                    "plugin_set_recapture_shapes",
                    "plugin_forward_hot_reload",
                    "plugin_forward_hot_reload",
                    "plugin_restore_forward",
                ],
            )


@pytest.mark.parametrize(
    "option,value",
    [
        ("--timeout-s", "1e20"),
        ("--timeout-s", "nan"),
        ("--timeout-s", "-1"),
        ("--pause-retract", "http://127.0.0.1:invalid"),
    ],
)
def test_cli_reports_invalid_options_without_traceback(option, value, capsys):
    with pytest.raises(SystemExit) as failure:
        main(["restore", "--socket", "unused.sock", option, value])
    assert failure.value.code != 0
    error = capsys.readouterr().err
    assert ("timeout_s" if option == "--timeout-s" else "Invalid port") in error
    assert "Traceback" not in error


def test_paused_preflight_still_refuses_active_work_and_retained_kv():
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.pause_state import PauseState
    from sglang.srt.managers.scheduler_components.request_list import ListKind

    waiting = SimpleNamespace(kv=SimpleNamespace(holds_kv=False))
    scheduler = SimpleNamespace(
        pause_state=PauseState(),
        running_batch=ScheduleBatch(reqs=[]),
        last_batch=None,
        inflight_steps=[],
        _pp_microbatches_drained=lambda: True,
        request_lists=lambda: {ListKind.WAITING: [waiting]},
        request_receiver=SimpleNamespace(has_pending=lambda: False),
        uocr_runtime=None,
        disaggregation_mode=None,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
    )
    scheduler.is_fully_idle = Scheduler.is_fully_idle.__get__(scheduler)
    scheduler._pending_results = Scheduler._pending_results.__get__(scheduler)
    runner = SimpleNamespace(prefill_cuda_graph_runner=None, eager_runner=None)
    slot = SimpleNamespace(broken=False, active="original")
    parallel = SimpleNamespace(num_dp_ranks=1, pp_size=1)
    with (
        patch.dict(os.environ, {plugin.ENABLE_ENV: "1"}),
        patch.object(fhr, "_parallel", return_value=parallel),
        patch.object(fhr, "_cpu_backend", return_value="gloo"),
        patch(
            "sglang.srt.managers.scheduler.get_schedule",
            return_value=SimpleNamespace(launches_before_result=True),
        ),
    ):
        with pytest.raises(RuntimeError, match=plugin.BUSY_REFUSAL):
            fhr._preflight(scheduler, runner, slot)
        scheduler.pause_state.pause()
        assert fhr._preflight(scheduler, runner, slot) == "original"
        for active in (
            patch.object(waiting.kv, "holds_kv", True),
            patch.object(scheduler, "running_batch", ScheduleBatch(reqs=[waiting])),
            patch.object(scheduler, "last_batch", ScheduleBatch(reqs=[waiting])),
            patch.object(scheduler, "inflight_steps", [object()]),
        ):
            with active, pytest.raises(RuntimeError, match=plugin.BUSY_REFUSAL):
                fhr._preflight(scheduler, runner, slot)


def test_pause_retract_authenticates_and_continues_after_failure():
    events = []

    def post(url, *, json, headers, timeout):
        assert headers == {"Authorization": "Bearer secret"}
        events.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url))

    with (
        patch.object(httpx, "post", post),
        pytest.raises(RuntimeError, match="refused"),
    ):
        with plugin.pause_retract("http://localhost/", admin_api_key="secret"):
            raise RuntimeError("refused")
    assert events == [
        ("http://localhost/pause_generation", {"mode": "retract"}),
        ("http://localhost/continue_generation", {}),
    ]


@pytest.mark.parametrize("recovery_fails", [False, True])
def test_lost_pause_reply_preserves_original_error(recovery_fails):
    paused = False
    lost = httpx.ReadTimeout("pause reply lost")

    def post(url, **kwargs):
        nonlocal paused
        if url.endswith("/pause_generation"):
            paused = True
            raise lost
        assert url.endswith("/continue_generation")
        paused = False
        if recovery_fails:
            raise httpx.ReadTimeout("resume reply lost")
        return httpx.Response(200, request=httpx.Request("POST", url))

    with patch.object(httpx, "post", post), pytest.raises(httpx.ReadTimeout) as exc:
        with plugin.pause_retract("http://localhost"):
            pytest.fail("swap ran without a pause acknowledgement")
    assert exc.value is lost
    assert not paused


@pytest.mark.parametrize("status", [401, 500])
def test_rejected_pause_never_resumes(status):
    def post(url, **kwargs):
        if not url.endswith("/pause_generation"):
            pytest.fail("continued someone else's pause")
        return httpx.Response(status, request=httpx.Request("POST", url))

    with patch.object(httpx, "post", post), pytest.raises(httpx.HTTPStatusError):
        with plugin.pause_retract("http://localhost"):
            pytest.fail("swap ran after pause rejection")


@pytest.mark.parametrize("fail_during_pause", [False, True])
def test_engine_resumes_after_failure(fail_during_pause):
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    class LocalManager:
        tokenizer_ipc_name = None
        is_pause_cond = asyncio.Condition()
        checkpoint_active = False
        pause_generation = TokenizerManager.pause_generation
        continue_generation = TokenizerManager.continue_generation
        _refuse_continue_during_checkpoint = (
            TokenizerManager._refuse_continue_during_checkpoint
        )

        async def _async_dispatch_to_scheduler(self, request):
            if self.is_pause:
                assert request.mode == "retract"
                if fail_during_pause:
                    raise RuntimeError("refused")

    manager = LocalManager()
    loop = asyncio.new_event_loop()
    try:
        engine = SimpleNamespace(tokenizer_manager=manager, loop=loop)
        with pytest.raises(RuntimeError, match="refused"):
            with plugin.pause_retract(engine):
                assert manager.is_pause
                raise RuntimeError("refused")
        assert not manager.is_pause
    finally:
        loop.close()
