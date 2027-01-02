"""KeyboardInterrupt during launch kills only the workers this launch started."""

import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import ExitStack, suppress
from unittest.mock import DEFAULT, MagicMock, patch

import psutil

from sglang.srt.entrypoints.engine import Engine, SchedulerInitResult
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, run_in_child

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sleeper(*args, **kwargs):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        time.sleep(1)


def _scheduler_init_probe(ready_path):
    import types

    signal.signal(signal.SIGINT, signal.default_int_handler)

    from sglang.srt.managers import scheduler as scheduler_mod

    scheduler_mod.load_plugins = lambda: None
    scheduler_mod.activate_foundry = lambda *a, **k: None
    scheduler_mod.resolve_spawn_dp_rank = lambda dp_rank: dp_rank
    scheduler_mod.publish = lambda *a, **k: None
    scheduler_mod.configure_scheduler_process = lambda *a, **k: None
    scheduler_mod.get_observability = lambda: types.SimpleNamespace(enable_trace=False)
    scheduler_mod.install_megakernel_hooks = lambda *a, **k: None
    scheduler_mod.get_foundry_adapter = lambda: types.SimpleNamespace(
        log_init_summary=lambda: None
    )
    scheduler_mod.spawn_world_rank = lambda *a, **k: 0
    scheduler_mod.SpawnRanks = lambda **kwargs: None

    class BlockingScheduler:
        def __init__(self, *a, **k):
            with open(ready_path, "w") as f:
                f.write(str(os.getpid()))
            while True:
                time.sleep(1)

    scheduler_mod.Scheduler = BlockingScheduler
    scheduler_mod.run_scheduler_process(
        types.SimpleNamespace(ep_join_mode=None),
        types.SimpleNamespace(),
        0,
        0,
        0,
        0,
        None,
    )


def _rank_sigquit_probe(
    server_args,
    port_args,
    gpu_id,
    tp_rank,
    pp_rank,
    dp_rank,
    pipe_writer,
    *display_ranks,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    directory = os.environ["R3_TEST_DIR"]
    pid_path = os.path.join(directory, f"rank_{tp_rank}.pid")
    with open(pid_path + ".tmp", "w") as f:
        f.write(str(os.getpid()))
    os.replace(pid_path + ".tmp", pid_path)
    if tp_rank == 0:
        while True:
            time.sleep(1)
    rank0_path = os.path.join(directory, "rank_0.pid")
    deadline = time.time() + 30
    while time.time() < deadline and not os.path.exists(rank0_path):
        time.sleep(0.01)
    rank0 = int(open(rank0_path).read())
    while time.time() < deadline:
        try:
            proc = psutil.Process(rank0)
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.Error:
            break
        time.sleep(0.01)
    os.kill(int(os.environ["R3_TEST_PID"]), signal.SIGQUIT)
    while True:
        time.sleep(1)


class _PopenProc:
    def __init__(self, popen):
        self._p = popen
        self.pid = popen.pid

    def is_alive(self):
        return self._p.poll() is None

    def join(self, timeout=None):
        try:
            self._p.wait(timeout=timeout)
        except Exception:
            pass

    def terminate(self):
        try:
            self._p.terminate()
        except Exception:
            pass

    def kill(self):
        try:
            self._p.kill()
        except Exception:
            pass


class _DaemonProc:
    """Fake daemon handle: ignores SIGTERM and dies `reap_secs` after SIGKILL."""

    def __init__(self, pid, reap_secs=None, on_terminate=None):
        self.pid = pid
        self._reap_secs = reap_secs
        self._on_terminate = on_terminate
        self._killed_at = None

    def is_alive(self):
        if self._killed_at is None:
            return True
        return self._reap_secs is None or (
            time.monotonic() < self._killed_at + self._reap_secs
        )

    def terminate(self):
        if self._on_terminate is not None:
            self._on_terminate()

    def kill(self):
        self._killed_at = time.monotonic()

    def join(self, timeout=None):
        if self._killed_at is None or self._reap_secs is None or timeout is None:
            return
        remaining = self._killed_at + self._reap_secs - time.monotonic()
        time.sleep(max(0.0, min(timeout, remaining)))


def _spawn():
    return subprocess.Popen(["sh", "-c", "trap '' INT; sleep 60"])


def _kill(pids):
    for pid in pids:
        with suppress(psutil.Error):
            psutil.Process(pid).kill()


class _CleanupTestCase(CustomTestCase):
    def _assert_dead(self, pids):
        procs = [psutil.Process(pid) for pid in pids if psutil.pid_exists(pid)]
        _, alive = psutil.wait_procs(procs, timeout=5)
        self.assertFalse(alive, f"workers survived: {[p.pid for p in alive]}")


def _run_launch(engine_mod, sa, init, *extra):
    with ExitStack() as stack:
        for cm in (
            patch.multiple(
                engine_mod,
                configure_logger=DEFAULT,
                _set_envs_and_config=DEFAULT,
                load_plugins=DEFAULT,
                resolve_auto_parsers=DEFAULT,
                _check_rust_server_warmups=DEFAULT,
            ),
            patch.object(ServerArgs, "check_server_args", new=lambda self: None),
            patch.object(engine_mod.PortArgs, "init_new", return_value=MagicMock()),
            patch.object(
                engine_mod.Engine,
                "_launch_scheduler_processes",
                return_value=(init, []),
            ),
            *extra,
        ):
            stack.enter_context(cm)
        return Engine._launch_subprocesses(
            server_args=sa,
            init_tokenizer_manager_func=lambda *a: (MagicMock(), MagicMock()),
            run_scheduler_process_func=_sleeper,
            run_detokenizer_process_func=_sleeper,
        )


class TestEngineInterruptCleanup(_CleanupTestCase):
    def test_launch_subprocesses_cleanup(self):
        from sglang.srt.entrypoints import engine as engine_mod

        unrelated = _spawn()
        self.addCleanup(unrelated.wait)
        self.addCleanup(_kill, [unrelated.pid])
        init = SchedulerInitResult(
            scheduler_infos=[],
            all_child_pids=[],
            wait_for_ready=lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        sa = ServerArgs(
            model_path="dummy", port=get_free_port(), detokenizer_worker_num=2
        )
        with self.assertRaises(KeyboardInterrupt):
            _run_launch(
                engine_mod,
                sa,
                init,
                patch.object(
                    engine_mod, "run_multi_detokenizer_router_process", _sleeper
                ),
            )
        pids = list(init.all_child_pids)
        self.addCleanup(_kill, pids)
        self.assertEqual(len(pids), 3)
        self._assert_dead(pids)
        self.assertIsNone(unrelated.poll())

        daemon = _spawn()
        self.addCleanup(daemon.wait)
        self.addCleanup(_kill, [daemon.pid])
        sa = ServerArgs(
            model_path="dummy", port=get_free_port(), weight_cache_mode="daemon"
        )
        result = _run_launch(
            engine_mod,
            sa,
            SchedulerInitResult(
                scheduler_infos=[], all_child_pids=[], wait_for_ready=lambda: None
            ),
            patch.dict(os.environ, {"SGLANG_RUST_SERVER": "1"}),
            patch.multiple(
                engine_mod.Engine,
                _launch_weight_cache_daemons=MagicMock(return_value=[daemon]),
                _set_startup_time=MagicMock(),
            ),
            patch.multiple(
                engine_mod,
                start_disagg_service_for_rust_server=MagicMock(return_value=None),
                SubprocessWatchdog=MagicMock(return_value=MagicMock()),
            ),
        )
        self.assertEqual(result[-1], [daemon])

    def test_launch_server_interrupt_kills_workers(self):
        from sglang.srt.entrypoints import http_server

        worker = _spawn()
        self.addCleanup(worker.wait)
        self.addCleanup(_kill, [worker.pid])
        init = SchedulerInitResult(scheduler_infos=[], all_child_pids=[worker.pid])
        with (
            patch.multiple(
                http_server,
                _reserve_http_socket=MagicMock(return_value=None),
                _limit_tokenizer_intra_op_threads=MagicMock(),
                get_parallel=MagicMock(return_value=types.SimpleNamespace(node_rank=0)),
                _setup_and_run_http_server=MagicMock(side_effect=KeyboardInterrupt),
            ),
            patch.object(
                http_server.Engine,
                "_launch_subprocesses",
                return_value=(None, None, None, init, None, []),
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            http_server.launch_server(ServerArgs(model_path="dummy", port=0))
        self._assert_dead([worker.pid])


class TestStopRollbackFixes(_CleanupTestCase):
    def test_scheduler_init_ignores_sigint(self):
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as tmp:
            ready_path = os.path.join(tmp, "ready")
            proc = ctx.Process(
                target=run_in_child, args=(_scheduler_init_probe, ready_path)
            )
            proc.start()

            def cleanup_proc():
                if proc.is_alive():
                    proc.kill()
                proc.join()

            self.addCleanup(cleanup_proc)
            deadline = time.time() + 30
            while time.time() < deadline and not os.path.exists(ready_path):
                if proc.exitcode is not None:
                    break
                time.sleep(0.05)
            self.assertTrue(os.path.exists(ready_path), f"child died: {proc.exitcode}")
            os.kill(proc.pid, signal.SIGINT)
            deadline = time.time() + 5
            while time.time() < deadline and proc.exitcode is None:
                time.sleep(0.05)
            self.assertIsNone(proc.exitcode, "SIGINT killed Scheduler() during init")

    def test_rollback_ignores_sigquit_and_second_sigint(self):
        from sglang.srt.entrypoints import engine as engine_mod
        from sglang.srt.server_args import PortArgs

        fake_port_args = PortArgs(
            tokenizer_ipc_name="ipc://t",
            scheduler_input_ipc_name="ipc://s",
            detokenizer_ipc_name="ipc://d",
            nccl_port=29613,
            metrics_ipc_name="ipc://m",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
            instance_id="test-rollback",
        )
        with tempfile.TemporaryDirectory() as tmp:
            pids = []
            sigquits = []
            during = []
            previous_int = signal.getsignal(signal.SIGINT)
            previous_quit = signal.getsignal(signal.SIGQUIT)
            sigquit_handler = lambda signum, frame: sigquits.append(signum)
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.signal(signal.SIGQUIT, sigquit_handler)
            real_kill = engine_mod.kill_process_tree
            kill_calls = []

            def slow_kill(pid, *args, **kwargs):
                kill_calls.append(pid)
                during.append(
                    (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGQUIT))
                )
                result = real_kill(pid, *args, **kwargs)
                if len(kill_calls) == 1:
                    timer = threading.Timer(
                        0.2, os.kill, args=(os.getpid(), signal.SIGINT)
                    )
                    timer.start()
                    time.sleep(0.5)
                    timer.join()
                return result

            def init_tokenizer(*args):
                deadline = time.time() + 30
                while time.time() < deadline:
                    if all(
                        os.path.exists(os.path.join(tmp, f"rank_{r}.pid"))
                        for r in (0, 1)
                    ):
                        break
                    time.sleep(0.02)
                for r in (0, 1):
                    path = os.path.join(tmp, f"rank_{r}.pid")
                    if os.path.exists(path):
                        pids.append(int(open(path).read()))
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1)
                return MagicMock(), MagicMock()

            try:
                with ExitStack() as stack:
                    for cm in (
                        patch.multiple(
                            engine_mod,
                            configure_logger=DEFAULT,
                            _set_envs_and_config=DEFAULT,
                            load_plugins=DEFAULT,
                            resolve_auto_parsers=DEFAULT,
                            _check_rust_server_warmups=DEFAULT,
                            SubprocessWatchdog=MagicMock(),
                        ),
                        patch.object(
                            ServerArgs, "check_server_args", new=lambda self: None
                        ),
                        patch.object(
                            engine_mod.PortArgs,
                            "init_new",
                            return_value=fake_port_args,
                        ),
                        patch.object(
                            engine_mod.Engine,
                            "_launch_detokenizer_subprocesses",
                            return_value=([], []),
                        ),
                        patch.object(engine_mod, "kill_process_tree", slow_kill),
                        patch.dict(
                            os.environ,
                            {"R3_TEST_DIR": tmp, "R3_TEST_PID": str(os.getpid())},
                        ),
                    ):
                        stack.enter_context(cm)
                    sa = ServerArgs(
                        model_path="dummy",
                        host="127.0.0.1",
                        port=get_free_port(),
                        device="cpu",
                        tp_size=2,
                    )
                    with self.assertRaises(KeyboardInterrupt):
                        Engine._launch_subprocesses(
                            server_args=sa,
                            init_tokenizer_manager_func=init_tokenizer,
                            run_scheduler_process_func=_rank_sigquit_probe,
                            run_detokenizer_process_func=_sleeper,
                        )
                self.assertEqual(len(pids), 2, f"both ranks must be ready: {pids}")
            finally:
                restored_int = signal.getsignal(signal.SIGINT)
                restored_quit = signal.getsignal(signal.SIGQUIT)
                signal.signal(signal.SIGINT, previous_int)
                signal.signal(signal.SIGQUIT, previous_quit)
                self.addCleanup(_kill, pids)
                self._assert_dead(pids)
            self.assertEqual(sigquits, [])
            self.assertEqual(restored_int, signal.default_int_handler)
            self.assertIs(restored_quit, sigquit_handler)
            self.assertEqual(during[0], (signal.SIG_IGN, signal.SIG_IGN))

    def test_stop_subprocesses_restores_handlers_on_error(self):
        from sglang.srt.entrypoints import engine as engine_mod

        previous_int = signal.getsignal(signal.SIGINT)
        previous_quit = signal.getsignal(signal.SIGQUIT)
        sentinel_int = lambda signum, frame: None
        sentinel_quit = lambda signum, frame: None
        signal.signal(signal.SIGINT, sentinel_int)
        signal.signal(signal.SIGQUIT, sentinel_quit)
        try:
            init = types.SimpleNamespace(all_child_pids=[123])
            observed = {}

            def fail(pid):
                observed["int"] = signal.getsignal(signal.SIGINT)
                observed["quit"] = signal.getsignal(signal.SIGQUIT)
                raise RuntimeError("stuck")

            with patch.object(engine_mod, "kill_process_tree", fail):
                with self.assertRaises(RuntimeError):
                    Engine._stop_subprocesses(init, None, None)
            self.assertEqual(observed, {"int": signal.SIG_IGN, "quit": signal.SIG_IGN})
            self.assertIs(signal.getsignal(signal.SIGINT), sentinel_int)
            self.assertIs(signal.getsignal(signal.SIGQUIT), sentinel_quit)
        finally:
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGQUIT, previous_quit)

    def test_multi_tokenizer_daemon_stops_before_sweep(self):
        from sglang.srt.entrypoints import engine as engine_mod
        from sglang.srt.entrypoints import http_server

        self.addCleanup(signal.signal, signal.SIGQUIT, signal.getsignal(signal.SIGQUIT))
        with tempfile.TemporaryDirectory() as tmp:
            socket_path = os.path.join(tmp, "daemon.sock")
            ready_path = os.path.join(tmp, "daemon.ready")
            code = (
                "from sglang.srt.weight_cache.daemon import WeightCacheDaemon\n"
                "d = object.__new__(WeightCacheDaemon)\n"
                f"d.socket_path = {socket_path!r}\n"
                f"d.ready_path = {ready_path!r}\n"
                "d.config = {}\n"
                "d.gpu_id = 0\n"
                "d.publisher = None\n"
                "d.serve(no_sigint=True)\n"
            )
            daemon = subprocess.Popen([sys.executable, "-c", code])
            wrapper = _PopenProc(daemon)

            def cleanup_daemon():
                if daemon.poll() is None:
                    daemon.kill()
                daemon.wait()

            self.addCleanup(cleanup_daemon)
            deadline = time.time() + 30
            while time.time() < deadline:
                if os.path.exists(socket_path) and os.path.exists(ready_path):
                    break
                time.sleep(0.05)
            self.assertTrue(os.path.exists(socket_path))
            self.assertTrue(os.path.exists(ready_path))

            def fake_uvicorn(*args, **kwargs):
                os.kill(daemon.pid, signal.SIGINT)
                time.sleep(1.2)
                self.assertIsNone(
                    daemon.poll(),
                    "the daemon must ignore the Stop SIGINT, or the sweep is untested",
                )

            def fake_sweep(parent_pid, include_parent=True, **kwargs):
                if daemon.poll() is None:
                    os.kill(daemon.pid, signal.SIGKILL)
                daemon.wait(timeout=5)

            class FakeRouter:
                def __init__(self, server_args, port_args):
                    self.startup_time = {}
                    self.max_req_len = 128
                    self.max_req_input_len = 128
                    self.socket_mapping = types.SimpleNamespace(
                        clear_all_sockets=lambda: None
                    )

                def set_startup_time(self, startup_time):
                    self.startup_time = startup_time

                def dispatch_to_scheduler(self, obj):
                    pass

            fake_init = SchedulerInitResult(
                scheduler_infos=[
                    {"max_req_len": 128, "max_req_input_len": 128, "startup_time": {}}
                ],
                all_child_pids=[],
                wait_for_ready=lambda: None,
                block_until_scheduler_exits=lambda: None,
            )
            with ExitStack() as stack:
                for cm in (
                    patch.multiple(
                        engine_mod,
                        configure_logger=DEFAULT,
                        _set_envs_and_config=DEFAULT,
                        load_plugins=DEFAULT,
                        resolve_auto_parsers=DEFAULT,
                        _check_rust_server_warmups=DEFAULT,
                        SubprocessWatchdog=MagicMock(),
                    ),
                    patch.object(
                        ServerArgs, "check_server_args", new=lambda self: None
                    ),
                    patch.object(
                        engine_mod.PortArgs, "init_new", return_value=MagicMock()
                    ),
                    patch.object(engine_mod, "MultiTokenizerRouter", FakeRouter),
                    patch.object(
                        engine_mod.Engine,
                        "_launch_scheduler_processes",
                        return_value=(fake_init, []),
                    ),
                    patch.object(
                        engine_mod.Engine,
                        "_launch_detokenizer_subprocesses",
                        return_value=([], []),
                    ),
                    patch.object(
                        engine_mod.Engine,
                        "_launch_weight_cache_daemons",
                        return_value=[wrapper],
                    ),
                    patch.object(http_server, "_reserve_http_socket", lambda sa: None),
                    patch.object(
                        http_server, "_limit_tokenizer_intra_op_threads", lambda: None
                    ),
                    patch.object(
                        http_server,
                        "write_data_for_multi_tokenizer",
                        lambda *a, **k: MagicMock(),
                    ),
                    patch.object(
                        http_server, "unlink_pushed_counts", lambda *a, **k: None
                    ),
                    patch.object(
                        http_server, "set_uvicorn_logging_configs", lambda *a, **k: None
                    ),
                    patch.object(http_server, "_run_uvicorn_workers", fake_uvicorn),
                    patch.object(
                        http_server, "wait_for_schedulers_to_exit", lambda: None
                    ),
                    patch.object(http_server, "kill_process_tree", fake_sweep),
                ):
                    stack.enter_context(cm)
                sa = ServerArgs(
                    model_path="dummy",
                    host="127.0.0.1",
                    port=get_free_port(),
                    device="cpu",
                    tokenizer_worker_num=2,
                    weight_cache_mode="daemon",
                )
                http_server.launch_server(
                    sa,
                    init_tokenizer_manager_func=lambda sa, pa: (None, None),
                    run_scheduler_process_func=lambda *a, **k: None,
                    run_detokenizer_process_func=lambda *a, **k: None,
                )
            self.assertFalse(os.path.exists(socket_path))
            self.assertFalse(os.path.exists(ready_path))


class TestWeightCacheDaemonTeardown(CustomTestCase):
    def test_stragglers_killed_together_before_daemons_stop(self):
        """Two straggler schedulers, the second SIGQUITting us once the first
        dies: no SIGQUIT handler runs, both are dead before the daemon gets
        SIGTERM, and the reap waits are shared, not added up."""
        from sglang.srt.entrypoints import http_server
        from sglang.srt.utils import process as process_mod

        straggler_a = subprocess.Popen(
            ["sglang::scheduler", "60"], executable="/bin/sleep"
        )
        self.addCleanup(straggler_a.wait)
        self.addCleanup(_kill, [straggler_a.pid])
        with tempfile.TemporaryDirectory() as tmp:
            ready_path = os.path.join(tmp, "b.ready")
            code = (
                "import os, signal, time\n"
                "import psutil, setproctitle\n"
                f"a_pid = {straggler_a.pid}\n"
                "setproctitle.setproctitle('sglang::scheduler_TP1')\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                f"open({ready_path!r}, 'w').write(str(os.getpid()))\n"
                "while True:\n"
                "    try:\n"
                "        p = psutil.Process(a_pid)\n"
                "        if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:\n"
                "            break\n"
                "    except psutil.Error:\n"
                "        break\n"
                "    time.sleep(0.001)\n"
                f"os.kill({os.getpid()}, signal.SIGQUIT)\n"
                "while True:\n"
                "    time.sleep(1)\n"
            )
            straggler_b = subprocess.Popen([sys.executable, "-c", code])
            self.addCleanup(straggler_b.wait)
            self.addCleanup(_kill, [straggler_b.pid])
            deadline = time.time() + 30
            while time.time() < deadline and not os.path.exists(ready_path):
                time.sleep(0.02)
            self.assertTrue(os.path.exists(ready_path))

            sigquits = []
            previous_sigquit = signal.getsignal(signal.SIGQUIT)
            signal.signal(signal.SIGQUIT, lambda signum, frame: sigquits.append(signum))
            real_kill = http_server.kill_process_tree
            events = []

            def kill_or_sweep(parent_pid, *args, **kwargs):
                if parent_pid == os.getpid():
                    events.append("sweep")
                    return
                events.append("kill")
                real_kill(parent_pid, *args, **kwargs)

            def daemon_terminated():
                dead = straggler_a.poll() is not None and straggler_b.poll() is not None
                events.append(("daemon_term", "both_dead" if dead else "alive"))

            daemon = _DaemonProc(
                pid=424244, reap_secs=0.0, on_terminate=daemon_terminated
            )
            hold = 2.0
            first_seen = {}

            def held(procs):
                now = time.monotonic()
                return [
                    p for p in procs if now < first_seen.setdefault(p.pid, now) + hold
                ]

            try:
                with ExitStack() as stack:
                    stack.enter_context(
                        patch.object(
                            http_server, "wait_for_schedulers_to_exit", lambda: None
                        )
                    )
                    stack.enter_context(
                        patch.object(http_server, "kill_process_tree", kill_or_sweep)
                    )
                    stack.enter_context(
                        patch.object(process_mod, "_still_holding_resources", held)
                    )
                    started = time.monotonic()
                    http_server._shutdown_schedulers_after_http_workers(
                        router=MagicMock(),
                        subprocess_watchdog=None,
                        weight_cache_daemon_procs=[daemon],
                    )
                    elapsed = time.monotonic() - started
            finally:
                signal.signal(signal.SIGQUIT, previous_sigquit)
            self.assertEqual(sigquits, [])
            self.assertEqual(
                events, ["kill", "kill", ("daemon_term", "both_dead"), "sweep"]
            )
            self.assertLess(elapsed, 2 * hold - 1.0)

    def test_slow_sigkill_teardown_is_waited_for(self):
        """A daemon whose GPU teardown takes 2s after SIGKILL is gone when
        _terminate_weight_cache_daemons() returns."""
        from sglang.srt.entrypoints import engine as engine_mod

        daemon = _DaemonProc(pid=424242, reap_secs=2.0)
        engine_mod.Engine._terminate_weight_cache_daemons([daemon])
        self.assertFalse(daemon.is_alive(), "returned while the daemon was still dying")

    def test_daemon_alive_after_the_sigkill_bound_is_logged(self):
        """A daemon that outlives the SIGKILL bound is logged with its pid, and
        the call still returns instead of raising."""
        from sglang.srt.entrypoints import engine as engine_mod

        daemon = _DaemonProc(pid=424243)
        with self.assertLogs(engine_mod.logger, level="WARNING") as logs:
            engine_mod.Engine._terminate_weight_cache_daemons([daemon])
        self.assertIn("424243", "\n".join(logs.output))
        self.assertIn("SIGKILL", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
