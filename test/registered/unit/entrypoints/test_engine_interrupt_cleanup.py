"""KeyboardInterrupt during launch kills only the workers this launch started."""

import os
import signal
import subprocess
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
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _sleeper(*args, **kwargs):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        time.sleep(1)


def _spawn():
    return subprocess.Popen(["sh", "-c", "trap '' INT; sleep 60"])


def _kill(pids):
    for pid in pids:
        with suppress(psutil.Error):
            psutil.Process(pid).kill()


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


class TestEngineInterruptCleanup(CustomTestCase):
    def _assert_dead(self, pids):
        procs = [psutil.Process(pid) for pid in pids if psutil.pid_exists(pid)]
        _, alive = psutil.wait_procs(procs, timeout=5)
        self.assertFalse(alive, f"workers survived: {[p.pid for p in alive]}")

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


if __name__ == "__main__":
    unittest.main()
