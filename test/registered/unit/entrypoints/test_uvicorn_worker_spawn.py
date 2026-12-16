"""uvicorn workers spawned by the multi-tokenizer HTTP server must not re-run
sglang's launcher module as ``__main__``: a slow main module would delay each
worker's health-check thread past the supervisor's timeout, and the
supervisor would kill and respawn it in a loop. A user's own launcher script
still runs in every worker.
"""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.request
from multiprocessing import spawn
from types import SimpleNamespace
from unittest import mock

from uvicorn.config import LOGGING_CONFIG

from sglang.srt.entrypoints import http_server, uvicorn_worker_spawn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_MAIN_KEYS = ("init_main_from_name", "init_main_from_path")

_SLOW_MAIN_SERVER = textwrap.dedent(
    """
    import sys
    import time

    if __name__ == "__mp_main__":
        time.sleep(600)


    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


    if __name__ == "__main__":
        import uvicorn

        from sglang.srt.entrypoints import uvicorn_worker_spawn

        # Stand in for python -m sglang.launch_server, whose re-import is slow
        # on a loaded host.
        uvicorn_worker_spawn._launched_by_sglang_entrypoint = lambda: True
        with uvicorn_worker_spawn.skip_main_reimport_in_spawned_workers():
            uvicorn.run(
                "slow_main_server:app",
                host="127.0.0.1",
                port=int(sys.argv[1]),
                workers=2,
                # Far below the 600 s re-import, with headroom for a loaded
                # CI runner to import uvicorn in the worker.
                timeout_worker_healthcheck=20,
                lifespan="off",
                log_level="warning",
            )
    """
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestUvicornWorkerSpawn(CustomTestCase):
    def test_media_worker_slots_survive_replacement_and_scaling(self):
        devices = ((2, "GPU-A"), (1, "GPU-B"), (2, "GPU-A"))
        app = uvicorn_worker_spawn.MediaWorkerApp("example:app", devices, {})
        config = SimpleNamespace(app=app, workers=3, timeout_worker_healthcheck=1)

        failed_config = None

        def make_worker(config, sockets):
            worker = mock.Mock(config=config, exitcode=None)
            worker.wait_until_ready.return_value = config is not failed_config
            return worker

        with (
            mock.patch.object(signal, "signal"),
            mock.patch.object(
                http_server.multiprocess, "Process", side_effect=make_worker
            ),
        ):
            supervisor = http_server._SigquitForwardingMultiprocess(config, sockets=[])
            supervisor.init_processes()
            workers = supervisor.processes
            configs = [p.config for p in workers]
            self.assertEqual(tuple(c.app.device for c in configs), devices)
            self.assertIsNone(app.device)

            first, middle, last = workers
            first.is_alive.return_value = last.is_alive.return_value = False
            supervisor.keep_subprocess_alive()
            self.assertIsNot(workers[0], first)
            self.assertIs(workers[1], middle)
            self.assertIsNot(workers[2], last)
            for worker, original in zip(workers, configs):
                self.assertIs(worker.config, original)

            before = workers.copy()
            # Abort the rollout if the second replacement fails to become ready.
            failed_config = configs[1]
            supervisor.restart_all()
            failed_config = None
            self.assertIsNot(workers[0], before[0])
            self.assertEqual(workers[1:], before[1:])

            supervisor.restart_all()
            for worker, original in zip(workers, configs):
                self.assertIs(worker.config, original)
            supervisor.handle_ttou()
            self.assertEqual(len(workers), 2)
            supervisor.handle_ttin()
            supervisor.handle_ttin()
            self.assertEqual(supervisor.processes_num, 3)
            self.assertEqual(tuple(p.config.app.device for p in workers), devices)

    def test_unconfigured_custom_launcher_keeps_original_spawn(self):
        original = spawn.get_preparation_data
        with (
            mock.patch.object(
                uvicorn_worker_spawn,
                "_launched_by_sglang_entrypoint",
                return_value=False,
            ),
            uvicorn_worker_spawn.worker_app("example:app", None, 2) as app,
        ):
            self.assertEqual(app, "example:app")
            self.assertIs(spawn.get_preparation_data, original)

    def test_gpu_assignment_count(self):
        with self.assertRaisesRegex(ValueError, "one GPU assignment"):
            with uvicorn_worker_spawn.worker_app("example:app", ((2, "GPU-A"),), 2):
                self.fail("Invalid assignments reached the supervisor")

    def test_gpu_mask_precedes_custom_launcher_and_app_import(self):
        original = spawn.get_preparation_data
        devices = ((2, "GPU-A"), (1, "GPU-B"))
        events = []

        def record(value):
            events.append((value, os.environ["CUDA_VISIBLE_DEVICES"]))

        with (
            mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2"),
            mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
            mock.patch.object(
                uvicorn_worker_spawn,
                "_launched_by_sglang_entrypoint",
                return_value=False,
            ),
            mock.patch("ctypes.CDLL") as driver,
            mock.patch.object(spawn, "prepare", side_effect=record),
            mock.patch("uvicorn.importer.import_from_string", side_effect=record),
            uvicorn_worker_spawn.worker_app("example:app", devices, 2) as app,
        ):
            driver.return_value.cuDeviceGetCount.return_value = 3
            data = spawn.get_preparation_data("worker")
            self.assertFalse(set(data).intersection(_MAIN_KEYS))
            self.assertTrue(set(app.launcher).intersection(_MAIN_KEYS))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2")
            app.device = devices[0]
            app()
            self.assertEqual(uvicorn_worker_spawn.worker_gpu, devices[0])
            self.assertEqual(
                events, [(app.launcher, "GPU-A"), ("example:app", "GPU-A")]
            )
        self.assertIs(spawn.get_preparation_data, original)

    def test_initialized_driver_prevents_late_remap(self):
        with (
            mock.patch("ctypes.CDLL") as driver,
            mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"),
            uvicorn_worker_spawn.worker_app("example:app", ((1, "GPU-B"),), 1) as app,
        ):
            driver.return_value.cuDeviceGetCount.return_value = 0
            with (
                self.assertLogs("uvicorn.error", level="ERROR") as logs,
                self.assertRaises(SystemExit),
            ):
                app()
            self.assertIn('if __name__ == "__main__":', logs.output[0])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_http_server_starts_uvicorn_workers_inside_the_context(self):
        self._check_worker_startup(None)

    def test_http_server_passes_devices_to_worker_factory(self):
        self._check_worker_startup(((2, "GPU-A"), (1, "GPU-B")))

    def _check_worker_startup(self, devices):
        original = spawn.get_preparation_data
        main_keys_seen_by_workers = []

        def fake_run_uvicorn_workers(app_path, **kwargs):
            def run():
                data = spawn.get_preparation_data("worker")
                main_keys_seen_by_workers.append([k for k in _MAIN_KEYS if k in data])

            if devices is None:
                self.assertIsInstance(app_path, str)
                self.assertNotIn("factory", kwargs)
                run()
            else:
                self.assertTrue(kwargs["factory"])
                self.assertEqual(app_path.devices, devices)
                run()
                self.assertIsNone(app_path.device)
                self.assertEqual(app_path.launcher, {})

        serving = SimpleNamespace(
            tokenizer_worker_num=2,
            enable_http2=False,
            enable_ssl_refresh=False,
            enable_http_worker_reuseport=False,
            host="127.0.0.1",
            port=30000,
            fastapi_root_path="",
            ssl_certfile=None,
            ssl_keyfile=None,
            ssl_ca_certs=None,
            ssl_keyfile_password=None,
        )
        with (
            mock.patch.object(
                uvicorn_worker_spawn,
                "_launched_by_sglang_entrypoint",
                return_value=True,
            ),
            mock.patch.object(http_server, "get_serving", return_value=serving),
            mock.patch.object(
                http_server,
                "get_observability",
                return_value=SimpleNamespace(
                    log_level_http=None, log_level="error", enable_metrics=False
                ),
            ),
            mock.patch.object(http_server, "set_global_state"),
            mock.patch.object(http_server, "_global_state", None),
            mock.patch.object(http_server, "write_data_for_multi_tokenizer"),
            mock.patch.object(http_server, "set_uvicorn_logging_configs"),
            mock.patch.dict(LOGGING_CONFIG["loggers"]),
            mock.patch.object(
                http_server,
                "_run_uvicorn_workers",
                side_effect=fake_run_uvicorn_workers,
            ),
            mock.patch.object(http_server, "_shutdown_schedulers_after_http_workers"),
        ):
            http_server._setup_and_run_http_server(
                server_args=None,
                tokenizer_manager=mock.Mock(),
                template_manager=None,
                # Workers > 1 removes the pushed-counts file on the way out.
                port_args=SimpleNamespace(instance_id=f"uvicorn-spawn-{os.getpid()}"),
                scheduler_infos=[{}],
                subprocess_watchdog=None,
                worker_gpu_devices=devices,
            )

        self.assertEqual(main_keys_seen_by_workers, [[]])
        self.assertIs(spawn.get_preparation_data, original)

    def test_workers_serve_although_main_module_is_slow(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with open(os.path.join(tmp_dir, "slow_main_server.py"), "w") as f:
                f.write(_SLOW_MAIN_SERVER)
            port = _free_port()
            proc = subprocess.Popen(
                [sys.executable, "slow_main_server.py", str(port)],
                cwd=tmp_dir,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 90
                body = None
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/", timeout=2
                        ) as r:
                            body = r.read()
                        break
                    except OSError:
                        time.sleep(0.5)
                self.assertEqual(body, b"ok")
            finally:
                # The workers share the supervisor's session: this also kills
                # the 600 s re-imports if the assertion failed.
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    unittest.main()
