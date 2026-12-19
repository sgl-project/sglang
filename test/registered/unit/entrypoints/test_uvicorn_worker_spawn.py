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
from contextlib import contextmanager
from multiprocessing import spawn
from types import SimpleNamespace
from typing import cast
from unittest import mock

from uvicorn.config import LOGGING_CONFIG, STARTUP_FAILURE, Config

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


@contextmanager
def _worker_id_config(*, native=True, official=True):
    def make_worker(config, sockets, worker_id):
        return mock.Mock(config=config, worker_id=worker_id)

    def legacy_worker(config, sockets):
        return mock.Mock(config=config)

    with (
        mock.patch.object(signal, "signal"),
        mock.patch.object(
            http_server.multiprocess,
            "Process",
            make_worker if native else legacy_worker,
        ),
        mock.patch.dict(os.environ, UVICORN_WORKER_ID="2"),
        mock.patch.object(
            uvicorn_worker_spawn,
            "_launched_by_sglang_entrypoint",
            return_value=official,
        ),
        uvicorn_worker_spawn.worker_config(
            "example:app", ((2, "GPU-A"), (0, "GPU-B")), workers=2, log_config=None
        ) as config,
    ):
        assert isinstance(config, uvicorn_worker_spawn.MediaWorkerConfig)
        yield config


class TestUvicornWorkerSpawn(CustomTestCase):
    def test_resolve_media_worker_gpus(self):
        args = mock.Mock(node_rank=0, use_ray=False, media_worker_gpu_ids=None)
        with mock.patch.object(http_server.torch, "cuda") as cuda:
            self.assertIsNone(http_server._resolve_media_worker_gpus(args))
            args.media_worker_gpu_ids = [2, 0, 2]
            args.node_rank = 1
            self.assertIsNone(http_server._resolve_media_worker_gpus(args))
            cuda.device_count.assert_not_called()
            cuda.get_device_properties.assert_not_called()

            cuda.device_count.return_value = 3
            cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(
                uuid=["GPU-A", "B", "C"][i]
            )
            for rank, use_ray in ((0, False), (1, True)):
                args.node_rank = rank
                args.use_ray = use_ray
                self.assertEqual(
                    http_server._resolve_media_worker_gpus(args),
                    ((2, "GPU-C"), (0, "GPU-A"), (2, "GPU-C")),
                )
            args.media_worker_gpu_ids = [3, 0, 1]
            with self.assertRaisesRegex(ValueError, "GPU 3 is out of range"):
                http_server._resolve_media_worker_gpus(args)

    def test_native_worker_ids_select_devices_and_limit_scaling(self):
        with _worker_id_config() as config:
            supervisor = http_server._SigquitForwardingMultiprocess(config, sockets=[])
            for method in (
                "init_processes",
                "keep_subprocess_alive",
                "restart_all",
                "handle_ttin",
            ):
                with mock.patch.object(
                    http_server.Multiprocess, method, autospec=True
                ) as upstream:
                    getattr(supervisor, method)()
                    upstream.assert_called_once_with(supervisor)
            supervisor.processes = [mock.Mock(), mock.Mock()]
            with mock.patch.object(http_server.Multiprocess, "handle_ttin") as expand:
                supervisor.handle_ttin()
                expand.assert_not_called()

            for index, expected in enumerate(config.devices, 1):
                os.environ["UVICORN_WORKER_ID"] = str(index)
                self.assertEqual(config.worker_device(), expected)
            os.environ.pop("UVICORN_WORKER_ID")
            with self.assertRaisesRegex(RuntimeError, "UVICORN_WORKER_ID"):
                config.worker_device()
            for invalid in ("0", "-1", "3", "bad"):
                os.environ["UVICORN_WORKER_ID"] = invalid
                with self.assertRaisesRegex(RuntimeError, "UVICORN_WORKER_ID"):
                    config.worker_device()

    def test_legacy_worker_ignores_inherited_id(self):
        with _worker_id_config(native=False) as config:
            config.device = config.devices[0]
            self.assertEqual(config.worker_device(), config.devices[0])

    def test_native_custom_launcher_binds_before_uvicorn_sets_worker_id(self):
        with _worker_id_config(official=False) as config:
            supervisor = http_server._SigquitForwardingMultiprocess(config, sockets=[])
            supervisor.init_processes()
            workers = cast(list[mock.Mock], supervisor.processes)
            self.assertEqual([w.worker_id for w in workers], [1, 2])
            self.assertEqual(
                tuple(w.config.worker_device() for w in workers), config.devices
            )

    def test_media_worker_slots_survive_replacement_and_scaling(self):
        devices = ((2, "GPU-A"), (1, "GPU-B"), (2, "GPU-A"))
        config = uvicorn_worker_spawn.MediaWorkerConfig(
            "example:app", devices, workers=3, log_config=None
        )

        failed_config = None

        def make_worker(config, sockets, worker_id=None):
            worker = mock.Mock(config=config, exitcode=None, worker_id=worker_id)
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
            workers = cast(list[mock.Mock], supervisor.processes)
            configs = [p.config for p in workers]
            self.assertEqual(tuple(c.device for c in configs), devices)
            self.assertIsNone(config.device)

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
            self.assertEqual(tuple(p.config.device for p in workers), devices)

    def test_unconfigured_custom_launcher_keeps_original_spawn(self):
        original = spawn.get_preparation_data
        with (
            mock.patch.object(
                uvicorn_worker_spawn,
                "_launched_by_sglang_entrypoint",
                return_value=False,
            ),
            uvicorn_worker_spawn.worker_config(
                "example:app", None, workers=2, log_config=None
            ) as config,
        ):
            self.assertIs(type(config), Config)
            self.assertEqual(config.app, "example:app")
            self.assertIs(spawn.get_preparation_data, original)

    def test_gpu_assignment_count(self):
        with self.assertRaisesRegex(ValueError, "one GPU assignment"):
            with uvicorn_worker_spawn.worker_config(
                "example:app", ((2, "GPU-A"),), workers=2, log_config=None
            ):
                self.fail("Invalid assignments reached the supervisor")

    def test_gpu_mask_precedes_custom_launcher_and_app_import(self):
        original = spawn.get_preparation_data
        devices = ((2, "GPU-A"), (1, "GPU-B"))
        events = []

        def record(value):
            events.append((value, os.environ["CUDA_VISIBLE_DEVICES"]))

        with (
            mock.patch.dict(
                os.environ, CUDA_VISIBLE_DEVICES="0,1,2", UVICORN_WORKER_ID="1"
            ),
            mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
            mock.patch.object(
                uvicorn_worker_spawn,
                "_launched_by_sglang_entrypoint",
                return_value=False,
            ),
            mock.patch("ctypes.CDLL") as driver,
            mock.patch.object(spawn, "prepare", side_effect=record),
            mock.patch.object(Config, "load", side_effect=lambda: record(config.app)),
            uvicorn_worker_spawn.worker_config(
                "example:app", devices, workers=2, log_config=None
            ) as config,
        ):
            driver.return_value.cuDeviceGetCount.return_value = 3
            driver.return_value.cuInit.return_value = 0
            data = spawn.get_preparation_data("worker")
            self.assertFalse(set(data).intersection(_MAIN_KEYS))
            assert isinstance(config, uvicorn_worker_spawn.MediaWorkerConfig)
            self.assertTrue(set(config.launcher).intersection(_MAIN_KEYS))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2")
            config.device = devices[0]
            config.get_loop_factory()
            self.assertEqual(events, [(config.launcher, "GPU-A")])
            config.load()
            self.assertEqual(uvicorn_worker_spawn.worker_gpu, devices[0])
            self.assertEqual(
                events, [(config.launcher, "GPU-A"), ("example:app", "GPU-A")]
            )
        self.assertIs(spawn.get_preparation_data, original)

    def test_launcher_cannot_redirect_worker_or_replace_shutdown_handler(self):
        config = uvicorn_worker_spawn.MediaWorkerConfig(
            "example:app", ((1, "GPU-B"),), workers=1, log_config=None
        )
        config.device = config.devices[0]
        config.launcher = {"init_main_from_path": "custom.py"}
        original = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, original)

        def replay(_):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-A"

        with (
            mock.patch.dict(os.environ),
            mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
            mock.patch("ctypes.CDLL") as driver,
            mock.patch.object(spawn, "prepare", side_effect=replay),
            mock.patch.object(Config, "load") as load,
        ):
            driver.return_value.cuDeviceGetCount.return_value = 3
            driver.return_value.cuInit.return_value = 0
            with (
                self.assertLogs("uvicorn.error", level="ERROR") as logs,
                self.assertRaises(SystemExit),
            ):
                config.load()
            self.assertIn("changed CUDA_VISIBLE_DEVICES", logs.output[0])
            self.assertIs(signal.getsignal(signal.SIGTERM), original)
            load.assert_not_called()

    def test_uvicorn_resolves_custom_app_factory(self):
        async def app(scope, receive, send):
            pass

        factory = mock.Mock(return_value=app)
        config = uvicorn_worker_spawn.MediaWorkerConfig(
            "custom:factory",
            ((1, "GPU-B"),),
            workers=1,
            log_config=None,
            proxy_headers=False,
        )
        with (
            mock.patch.dict(sys.modules, custom=SimpleNamespace(factory=factory)),
            mock.patch.dict(os.environ),
            mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
            mock.patch("ctypes.CDLL") as driver,
        ):
            config.device = config.devices[0]
            driver.return_value.cuDeviceGetCount.return_value = 3
            driver.return_value.cuInit.return_value = 0
            config.load()
        factory.assert_called_once_with()
        self.assertIs(config.loaded_app, app)

    def test_reject_mask_change_in_app_factory(self):
        def factory():
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-A"
            return mock.Mock()

        config = uvicorn_worker_spawn.MediaWorkerConfig(
            "custom:factory", ((1, "GPU-B"),), workers=1, log_config=None
        )
        config.device = config.devices[0]
        with (
            mock.patch.dict(sys.modules, custom=SimpleNamespace(factory=factory)),
            mock.patch.dict(os.environ),
            mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
            mock.patch("ctypes.CDLL") as driver,
            self.assertLogs("uvicorn.error", level="ERROR") as logs,
            self.assertRaises(SystemExit) as failure,
        ):
            driver.return_value.cuDeviceGetCount.return_value = 3
            driver.return_value.cuInit.return_value = 0
            config.load()
        self.assertIn("changed CUDA_VISIBLE_DEVICES", logs.output[0])
        self.assertEqual(failure.exception.code, STARTUP_FAILURE)

    def test_launcher_and_factory_exit_stop_worker_restarts(self):
        for stage in ("launcher", "factory"):
            with (
                self.subTest(stage=stage),
                mock.patch.dict(os.environ),
                mock.patch.object(uvicorn_worker_spawn, "worker_gpu", None),
                mock.patch("ctypes.CDLL") as driver,
                mock.patch.object(spawn, "prepare", side_effect=SystemExit(2)),
                mock.patch.object(Config, "load", side_effect=SystemExit(2)) as load,
            ):
                driver.return_value.cuDeviceGetCount.return_value = 3
                driver.return_value.cuInit.return_value = 0
                config = uvicorn_worker_spawn.MediaWorkerConfig(
                    "example:app", ((1, "GPU-B"),), workers=1, log_config=None
                )
                config.device = config.devices[0]
                if stage == "launcher":
                    config.launcher = {"init_main_from_path": "launcher.py"}
                config.get_loop_factory()
                with (
                    self.assertLogs("uvicorn.error", level="ERROR"),
                    self.assertRaises(SystemExit) as failure,
                ):
                    config.load()
                self.assertEqual(failure.exception.code, STARTUP_FAILURE)
                self.assertEqual(load.called, stage == "factory")
                self.assertIsNone(uvicorn_worker_spawn.worker_gpu)

    def test_initialized_driver_prevents_late_remap(self):
        with (
            mock.patch("ctypes.CDLL") as driver,
            mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"),
            uvicorn_worker_spawn.worker_config(
                "example:app", ((1, "GPU-B"),), workers=1, log_config=None
            ) as config,
        ):
            assert isinstance(config, uvicorn_worker_spawn.MediaWorkerConfig)
            config.device = config.devices[0]
            driver.return_value.cuDeviceGetCount.return_value = 0
            with (
                self.assertLogs("uvicorn.error", level="ERROR") as logs,
                self.assertRaises(SystemExit),
            ):
                config.load()
            self.assertIn('if __name__ == "__main__":', logs.output[0])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_http_server_starts_uvicorn_workers_inside_the_context(self):
        self._check_worker_startup(None)

    def test_http_server_passes_devices_to_worker_config(self):
        self._check_worker_startup(((2, "GPU-A"), (1, "GPU-B")))

    def _check_worker_startup(self, devices):
        original = spawn.get_preparation_data
        main_keys_seen_by_workers = []

        def fake_run_uvicorn_workers(config, **kwargs):
            data = spawn.get_preparation_data("worker")
            main_keys_seen_by_workers.append([k for k in _MAIN_KEYS if k in data])
            self.assertIsInstance(config.app, str)
            self.assertFalse(config.factory)
            if devices is None:
                self.assertIs(type(config), Config)
            else:
                self.assertEqual(config.devices, devices)
                self.assertIsNone(config.device)
                self.assertEqual(config.launcher, {})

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
