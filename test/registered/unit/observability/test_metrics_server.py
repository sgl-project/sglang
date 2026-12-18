"""Unit tests for the dedicated Prometheus ``--metrics-server-port`` listener."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi import FastAPI

from sglang.srt.entrypoints import server_utils
from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.network import try_bind_socket
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_METRIC_WRITER = """
import sys
from prometheus_client import Counter

Counter(sys.argv[1], "Cross-process test counter").inc(float(sys.argv[2]))
"""


def _write_multiproc_counter(
    multiproc_dir: str, metric_name: str, amount: float
) -> None:
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": multiproc_dir}
    subprocess.run(
        [sys.executable, "-c", _METRIC_WRITER, metric_name, str(amount)],
        env=env,
        check=True,
    )


def _remove_flat_dir(path: str) -> None:
    """Remove flat files written by prometheus_client multiprocess mode and the directory itself."""
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            os.unlink(entry.path)
    os.rmdir(path)


class TestDedicatedMetricsServer(CustomTestCase):
    def setUp(self):
        self._rust_server_override = envs.SGLANG_RUST_SERVER.override(False)
        self._rust_server_override.__enter__()
        self._orig_multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        self._tmp_dir = tempfile.mkdtemp(prefix="sglang_metrics_test_")
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = self._tmp_dir

    def tearDown(self):
        reset_context()
        self._rust_server_override.__exit__(None, None, None)
        if self._orig_multiproc_dir is None:
            os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        else:
            os.environ["PROMETHEUS_MULTIPROC_DIR"] = self._orig_multiproc_dir
        _remove_flat_dir(self._tmp_dir)

    def test_exact_route_offloaded_exposition_and_clean_shutdown(self):
        """Dedicated listener serves GET/HEAD /metrics via offloaded helper and reaps helper + socket on exit."""
        _write_multiproc_counter(self._tmp_dir, "sglang_test_worker_a_ticks", 2.0)
        _write_multiproc_counter(self._tmp_dir, "sglang_test_worker_b_ticks", 5.0)

        helper_pid = None
        with server_utils.dedicated_metrics_server("127.0.0.1", 0) as handle:
            bound_port = handle.port
            self.assertGreater(bound_port, 0)
            self.assertTrue(handle.thread.is_alive())
            base_url = f"http://127.0.0.1:{bound_port}"

            with httpx.Client(
                base_url=base_url,
                follow_redirects=False,
                trust_env=False,
                timeout=10.0,
            ) as client:
                resp = client.get("/metrics")
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/plain", resp.headers.get("content-type", ""))
                self.assertIn("sglang_test_worker_a_ticks_total 2.0", resp.text)
                self.assertIn("sglang_test_worker_b_ticks_total 5.0", resp.text)

                helper = handle.renderer._helper
                self.assertIsNotNone(helper)
                helper_pid = helper.proc.pid

                head_resp = client.head("/metrics")
                self.assertEqual(head_resp.status_code, 200)
                self.assertEqual(head_resp.content, b"")

                for forbidden_path in (
                    "/metrics/",
                    "/metrics/sub",
                    "/metricsfoo",
                    "/docs",
                    "/redoc",
                    "/openapi.json",
                    "/health",
                    "/health_generate",
                    "/server_info",
                    "/generate",
                    "/v1/completions",
                    "/",
                ):
                    with self.subTest(path=forbidden_path):
                        r = client.get(forbidden_path)
                        self.assertEqual(
                            r.status_code,
                            404,
                            f"{forbidden_path} returned {r.status_code} (location={r.headers.get('location')})",
                        )

                post_resp = client.post("/metrics")
                self.assertEqual(post_resp.status_code, 405)
                self.assertEqual(post_resp.headers.get("allow"), "GET, HEAD")

        self.assertFalse(handle.thread.is_alive())
        # Offloaded exposition helper is closed and reaped on lifespan shutdown.
        self.assertIsNone(handle.renderer._helper)
        self.assertIsNotNone(helper_pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(helper_pid, 0)
        # Port is released immediately after bounded shutdown.
        sock = try_bind_socket("127.0.0.1", bound_port)
        sock.close()

    def test_bind_conflict_fails_synchronously(self):
        """An already-bound port raises OSError immediately when entering dedicated_metrics_server."""
        occupied = try_bind_socket("127.0.0.1", 0, reuse_addr=False, listen=True)
        port = occupied.getsockname()[1]
        try:
            with self.assertRaises(OSError):
                with server_utils.dedicated_metrics_server("127.0.0.1", port):
                    self.fail(
                        "dedicated_metrics_server should not enter on an occupied port"
                    )
        finally:
            occupied.close()

    def test_dummy_health_check_server_mount_metrics_toggle(self):
        """Default mount_metrics=True keeps /metrics on dummy health app; False omits it while keeping func_timer."""
        for mount_metrics in (True, False):
            with self.subTest(mount_metrics=mount_metrics):
                captured_apps: list[FastAPI] = []

                def fake_config(app, **kwargs):
                    captured_apps.append(app)
                    return SimpleNamespace(**kwargs)

                class _FakeServer:
                    def __init__(self, config):
                        self.config = config

                    async def serve(self):
                        return

                with (
                    patch("uvicorn.Config", side_effect=fake_config),
                    patch("uvicorn.Server", side_effect=_FakeServer),
                    patch.object(server_utils, "enable_func_timer") as mock_timer,
                    patch.object(server_utils, "threading") as mock_threading,
                ):
                    server_utils.launch_dummy_health_check_server(
                        "127.0.0.1", 30000, True, mount_metrics=mount_metrics
                    )
                    mock_timer.assert_called_once()
                    mock_threading.Thread.return_value.start.assert_called_once()

                self.assertEqual(len(captured_apps), 1)
                routes = {getattr(r, "path", None) for r in captured_apps[0].routes}
                if mount_metrics:
                    self.assertIn("/metrics", routes)
                else:
                    self.assertNotIn("/metrics", routes)

    def test_http_server_lifespan_unset_vs_dedicated_port(self):
        """Unset metrics_server_port mounts /metrics on the main app; setting it skips main-app mount."""
        from sglang.srt.entrypoints import http_server

        for dedicated_port, expect_main_mount in ((None, True), (9090, False)):
            with self.subTest(metrics_server_port=dedicated_port):
                reset_context()
                sa = ServerArgs(
                    model_path="dummy",
                    enable_metrics=True,
                    metrics_server_port=dedicated_port,
                )
                sa.resolve_once()
                publish(sa, role="http_server")

                fake_app = FastAPI()
                fake_app.is_single_tokenizer_mode = True
                fake_app.server_args = sa
                fake_app.warmup_thread_kwargs = {}

                fake_renderer = SimpleNamespace(aclose=self._noop_async)

                async def run_lifespan():
                    async with http_server.lifespan(fake_app):
                        pass

                with (
                    patch.object(http_server, "app", fake_app),
                    patch.object(
                        http_server,
                        "_global_state",
                        SimpleNamespace(
                            tokenizer_manager=None,
                            template_manager=None,
                            scheduler_info={},
                        ),
                    ),
                    patch.object(http_server, "OpenAIServingCompletion"),
                    patch.object(http_server, "OpenAIServingEmbedding"),
                    patch.object(http_server, "CohereServingEmbedding"),
                    patch.object(http_server, "OpenAIServingClassify"),
                    patch.object(http_server, "OpenAIServingScore"),
                    patch.object(http_server, "OpenAIServingDecisions"),
                    patch.object(http_server, "OpenAIServingRerank"),
                    patch.object(http_server, "OpenAIServingTokenize"),
                    patch.object(http_server, "OpenAIServingDetokenize"),
                    patch.object(http_server, "OpenAIServingTranscription"),
                    patch.object(http_server, "OllamaServing"),
                    patch.object(http_server, "AnthropicServing"),
                    patch.object(http_server, "SystemOneServing"),
                    patch.object(
                        http_server,
                        "add_prometheus_middleware",
                        return_value=fake_renderer,
                    ) as mock_mount,
                    patch.object(http_server, "enable_func_timer") as mock_timer,
                    patch.object(
                        http_server, "init_http_request_metrics"
                    ) as mock_http_metrics,
                    patch.object(http_server, "_wait_and_warmup"),
                ):
                    # Set serving_chat_class on tokenizer_manager stub so OpenAI handlers
                    # initialize cleanly; the lifespan hangs the web search backend off
                    # the chat handler it returns, so that cannot be None.
                    http_server._global_state.tokenizer_manager = SimpleNamespace(
                        serving_chat_class=lambda *a, **kw: SimpleNamespace(),
                        server_args=sa,
                    )
                    asyncio.run(run_lifespan())
                    self.assertEqual(mock_mount.call_count, int(expect_main_mount))
                    mock_timer.assert_called_once()
                    mock_http_metrics.assert_called_once()

    @staticmethod
    async def _noop_async():
        return None

    def test_multi_worker_setup_starts_dedicated_metrics_server_once_in_parent(self):
        """With tokenizer_worker_num > 1, _setup_and_run_http_server owns one metrics listener in the parent."""
        from sglang.srt.entrypoints import http_server

        events: list[str] = []

        @contextmanager
        def fake_metrics_server(host, port, *, reserved_socket=None):
            events.append(f"start:{host}:{port}")
            try:
                yield SimpleNamespace(
                    host=host, port=port, reserved_socket=reserved_socket
                )
            finally:
                events.append("stop")

        fake_shm = SimpleNamespace(unlink=lambda: events.append("unlink"))
        fake_tm = SimpleNamespace(
            startup_time=0.0,
            socket_mapping=SimpleNamespace(
                clear_all_sockets=lambda: events.append("clear")
            ),
        )
        fake_serving = SimpleNamespace(
            host="0.0.0.0",
            port=30000,
            tokenizer_worker_num=4,
            ssl_certfile=None,
            ssl_keyfile=None,
            ssl_ca_certs=None,
            ssl_keyfile_password=None,
            enable_ssl_refresh=False,
            enable_http2=False,
            enable_http_worker_reuseport=False,
            fastapi_root_path="",
        )
        fake_obs = SimpleNamespace(
            enable_metrics=True,
            metrics_server_port=9090,
            log_level="info",
            log_level_http=None,
        )

        with (
            patch.object(http_server, "set_uvicorn_logging_configs"),
            patch.object(
                http_server, "write_data_for_multi_tokenizer", return_value=fake_shm
            ),
            patch.object(
                http_server,
                "dedicated_metrics_server",
                side_effect=fake_metrics_server,
            ),
            patch.object(http_server, "get_serving", return_value=fake_serving),
            patch.object(http_server, "get_observability", return_value=fake_obs),
            patch.object(
                http_server,
                "_run_uvicorn_workers",
                side_effect=lambda *a, **kw: events.append("workers"),
            ),
            patch.object(
                http_server,
                "_shutdown_schedulers_after_http_workers",
                side_effect=lambda **kw: events.append("shutdown_schedulers"),
            ),
            patch.object(http_server, "unlink_pushed_counts"),
        ):
            http_server._setup_and_run_http_server(
                server_args=ServerArgs(
                    model_path="dummy", enable_metrics=True, metrics_server_port=9090
                ),
                tokenizer_manager=fake_tm,
                template_manager=None,
                port_args=SimpleNamespace(instance_id="test"),
                scheduler_infos=[{}],
                subprocess_watchdog=None,
            )

        self.assertEqual(
            events,
            [
                "start:0.0.0.0:9090",
                "workers",
                "stop",
                "shutdown_schedulers",
                "unlink",
                "clear",
            ],
        )

    def test_unset_metrics_server_port_starts_no_dedicated_listener(self):
        """When metrics_server_port is None, multi-worker setup never starts a dedicated listener."""
        from sglang.srt.entrypoints import http_server

        events: list[str] = []
        fake_shm = SimpleNamespace(unlink=lambda: events.append("unlink"))
        fake_tm = SimpleNamespace(
            startup_time=0.0,
            socket_mapping=SimpleNamespace(
                clear_all_sockets=lambda: events.append("clear")
            ),
        )
        fake_serving = SimpleNamespace(
            host="0.0.0.0",
            port=30000,
            tokenizer_worker_num=2,
            ssl_certfile=None,
            ssl_keyfile=None,
            ssl_ca_certs=None,
            ssl_keyfile_password=None,
            enable_ssl_refresh=False,
            enable_http2=False,
            enable_http_worker_reuseport=False,
            fastapi_root_path="",
        )
        fake_obs = SimpleNamespace(
            enable_metrics=True,
            metrics_server_port=None,
            log_level="info",
            log_level_http=None,
        )

        with (
            patch.object(http_server, "app", FastAPI()),
            patch.object(http_server, "_global_state", None),
            patch.object(http_server, "set_uvicorn_logging_configs"),
            patch.object(
                http_server, "write_data_for_multi_tokenizer", return_value=fake_shm
            ),
            patch.object(http_server, "dedicated_metrics_server") as mock_dedicated,
            patch.object(http_server, "get_serving", return_value=fake_serving),
            patch.object(http_server, "get_observability", return_value=fake_obs),
            patch.object(
                http_server,
                "_run_uvicorn_workers",
                side_effect=lambda *a, **kw: events.append("workers"),
            ),
            patch.object(
                http_server,
                "_shutdown_schedulers_after_http_workers",
                side_effect=lambda **kw: events.append("shutdown_schedulers"),
            ),
            patch.object(http_server, "unlink_pushed_counts"),
        ):
            http_server._setup_and_run_http_server(
                server_args=ServerArgs(
                    model_path="dummy", enable_metrics=True, metrics_server_port=None
                ),
                tokenizer_manager=fake_tm,
                template_manager=None,
                port_args=SimpleNamespace(instance_id="test"),
                scheduler_infos=[{}],
                subprocess_watchdog=None,
            )
            mock_dedicated.assert_not_called()

        self.assertEqual(events, ["workers", "shutdown_schedulers", "unlink", "clear"])


class TestMetricsServerPortValidation(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(cls.parser)

    def setUp(self):
        self._rust_server_override = envs.SGLANG_RUST_SERVER.override(False)
        self._rust_server_override.__enter__()

    def tearDown(self):
        reset_context()
        self._rust_server_override.__exit__(None, None, None)

    def _resolve(self, argv: list[str]) -> ServerArgs:
        parsed = self.parser.parse_args(["--model", "dummy", *argv])
        sa = ServerArgs.from_cli_args(parsed)
        sa.resolve_once()
        return sa

    def test_default_is_none_and_valid_port_resolves(self):
        default_sa = self._resolve(["--enable-metrics"])
        self.assertIsNone(default_sa.metrics_server_port)

        valid_sa = self._resolve(["--enable-metrics", "--metrics-server-port", "9090"])
        self.assertEqual(valid_sa.metrics_server_port, 9090)

        # Equal to default bootstrap port is allowed when disaggregation is disabled.
        no_disagg = self._resolve(["--enable-metrics", "--metrics-server-port", "8998"])
        self.assertEqual(no_disagg.metrics_server_port, 8998)

    def test_invalid_configurations_fail_closed(self):
        cases = [
            (["--metrics-server-port", "9090"], "requires --enable-metrics"),
            (["--enable-metrics", "--metrics-server-port", "0"], "between 1 and 65535"),
            (
                ["--enable-metrics", "--metrics-server-port", "65536"],
                "between 1 and 65535",
            ),
            (
                [
                    "--enable-metrics",
                    "--port",
                    "30000",
                    "--metrics-server-port",
                    "30000",
                ],
                "must differ from --port",
            ),
            (
                [
                    "--enable-metrics",
                    "--grpc-port",
                    "50051",
                    "--metrics-server-port",
                    "50051",
                ],
                "must differ from --grpc-port",
            ),
            (
                [
                    "--enable-metrics",
                    "--disaggregation-mode",
                    "prefill",
                    "--disaggregation-bootstrap-port",
                    "8998",
                    "--metrics-server-port",
                    "8998",
                ],
                "must differ from --disaggregation-bootstrap-port",
            ),
            (
                [
                    "--enable-metrics",
                    "--nccl-port",
                    "29510",
                    "--metrics-server-port",
                    "29510",
                ],
                "must differ from --nccl-port",
            ),
            (
                [
                    "--enable-metrics",
                    "--nnodes",
                    "2",
                    "--dist-init-addr",
                    "127.0.0.1:29500",
                    "--metrics-server-port",
                    "29500",
                ],
                "must differ from --dist-init-addr port",
            ),
            (
                ["--enable-metrics", "--encoder-only", "--metrics-server-port", "9090"],
                "not supported with --encoder-only",
            ),
            (
                ["--enable-metrics", "--use-ray", "--metrics-server-port", "9090"],
                "not supported with --use-ray",
            ),
        ]
        for argv, pattern in cases:
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, pattern):
                    self._resolve(argv)

        with patch.object(envs.SGLANG_RUST_SERVER, "get", return_value=True):
            rust_sa = self._resolve(
                ["--enable-metrics", "--metrics-server-port", "9090"]
            )
            self.assertEqual(rust_sa.metrics_server_port, 9090)

    def test_port_args_rejects_internal_tcp_port_collisions(self):
        # Attention DP TCP branch: dist-init-addr=127.0.0.1:29500 -> port_base=29501,
        # detokenizer=29502, metrics_port=29504, scheduler_input=29505, load_collector=29506.
        for port, expected_name in (
            (29500, "dist_init_port"),
            (29501, "port_base"),
            (29502, "detokenizer_port"),
            (29504, "metrics_port"),
            (29505, "scheduler_input_port"),
            (29506, "load_collector_port"),
        ):
            with self.subTest(port=port, name=expected_name):
                sa = ServerArgs(
                    model_path="dummy",
                    attn_dp_size=2,
                    nnodes=2,
                    node_rank=0,
                    dist_init_addr="127.0.0.1:29500",
                    enable_metrics=True,
                    metrics_server_port=port,
                )
                with self.assertRaisesRegex(ValueError, expected_name):
                    PortArgs.init_new(sa)

    def test_port_args_unset_metrics_server_port_preserves_existing_ports(self):
        """Unset metrics_server_port leaves IPC and DP-TCP PortArgs allocation unchanged."""
        sa_ipc = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            nccl_port=29510,
            metrics_server_port=None,
        )
        ipc_ports = PortArgs.init_new(sa_ipc)
        self.assertEqual(ipc_ports.nccl_port, 29510)
        self.assertTrue(ipc_ports.metrics_ipc_name.startswith("ipc://"))

        sa_dp = ServerArgs(
            model_path="dummy",
            attn_dp_size=2,
            nnodes=2,
            node_rank=0,
            dist_init_addr="127.0.0.1:29500",
            enable_metrics=True,
            metrics_server_port=None,
        )
        with (
            patch("sglang.srt.server_args.wait_port_available"),
            patch(
                "sglang.srt.server_args.get_free_port_below_ephemeral",
                return_value=29600,
            ),
        ):
            dp_ports = PortArgs.init_new(sa_dp)
        self.assertTrue(dp_ports.metrics_ipc_name.endswith(":29504"))
        self.assertTrue(dp_ports.scheduler_input_ipc_name.endswith(":29505"))


class TestMetricsPortReservation(unittest.TestCase):
    def setUp(self):
        self._saved_rust_env = os.environ.get("SGLANG_RUST_SERVER")
        os.environ["SGLANG_RUST_SERVER"] = "0"

    def tearDown(self):
        if self._saved_rust_env is None:
            os.environ.pop("SGLANG_RUST_SERVER", None)
        else:
            os.environ["SGLANG_RUST_SERVER"] = self._saved_rust_env

    def test_reserve_metrics_socket_properties_dual_stack_and_busy_port(self):
        from sglang.srt.entrypoints.server_utils import (
            dedicated_metrics_server,
            reserve_metrics_socket,
        )
        from sglang.srt.utils.network import _is_port_free_on_both_families

        # Non-inheritable, bound without listen(), skipped by random-port picker.
        sock = reserve_metrics_socket("127.0.0.1", 0)
        try:
            port = sock.getsockname()[1]
            self.assertFalse(sock.get_inheritable())
            self.assertFalse(_is_port_free_on_both_families(port))
            with self.assertRaises(ConnectionRefusedError):
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    pass

            # Occupied port fails fast with OSError naming --metrics-server-port.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
                holder.bind(("127.0.0.1", 0))
                holder.listen(1)
                busy_port = holder.getsockname()[1]
                with self.assertRaisesRegex(OSError, "--metrics-server-port"):
                    reserve_metrics_socket("127.0.0.1", busy_port)
        finally:
            sock.close()

        # Hostname resolves and binds explicitly (never returns None).
        host_sock = reserve_metrics_socket("localhost", 0)
        try:
            self.assertGreater(host_sock.getsockname()[1], 0)
            self.assertFalse(host_sock.get_inheritable())
        finally:
            host_sock.close()

        # Dual-stack --host :: serves both IPv6 [::1] and IPv4 127.0.0.1 scrapers.
        can_dual_stack = False
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                probe.bind(("::", 0))
                can_dual_stack = True
        except OSError:
            can_dual_stack = False

        if can_dual_stack:
            multiproc_dir = tempfile.mkdtemp(prefix="metrics_dual_stack_")
            try:
                with patch.dict(
                    os.environ, {"PROMETHEUS_MULTIPROC_DIR": multiproc_dir}
                ):
                    with dedicated_metrics_server("::", 0) as handle:
                        for addr in (
                            f"http://127.0.0.1:{handle.port}",
                            f"http://[::1]:{handle.port}",
                        ):
                            with httpx.Client(
                                base_url=addr,
                                follow_redirects=False,
                                trust_env=False,
                                timeout=10.0,
                            ) as client:
                                resp = client.get("/metrics")
                                self.assertEqual(resp.status_code, 200, addr)
            finally:
                for entry in os.listdir(multiproc_dir):
                    os.unlink(os.path.join(multiproc_dir, entry))
                os.rmdir(multiproc_dir)

    def _run_launch_subprocesses_with_mocks(
        self,
        server_args,
        *,
        on_port_args=None,
        on_launch_schedulers=None,
        block_nonzero=True,
    ):
        from sglang.srt.entrypoints import engine as engine_mod

        fake_port_args = PortArgs(
            tokenizer_ipc_name="ipc://t",
            scheduler_input_ipc_name="ipc://s",
            detokenizer_ipc_name="ipc://d",
            nccl_port=29611,
            metrics_ipc_name="ipc://m",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
            instance_id="testinst",
        )
        fake_init = engine_mod.SchedulerInitResult(
            scheduler_infos=[
                {
                    "max_req_len": 128,
                    "max_req_input_len": 128,
                    "startup_time": {},
                }
            ]
        )

        def _port_args_init(sa):
            if on_port_args is not None:
                on_port_args(sa)
            return fake_port_args

        def _launch_sched(sa, pa, fn, **kw):
            if on_launch_schedulers is not None:
                on_launch_schedulers(sa, pa)
            return fake_init, []

        fake_tm = MagicMock()
        fake_tm.startup_time = {}
        fake_tm.cuda_vmm_feature_transport = MagicMock()
        fake_watchdog = MagicMock()

        with (
            patch.object(engine_mod, "configure_logger"),
            patch.object(engine_mod, "_set_envs_and_config"),
            patch.object(engine_mod, "load_plugins"),
            patch.object(server_args, "check_server_args"),
            patch.object(engine_mod, "resolve_auto_parsers"),
            patch.object(engine_mod, "_check_rust_server_warmups"),
            patch.object(engine_mod.PortArgs, "init_new", side_effect=_port_args_init),
            patch.object(
                engine_mod.Engine,
                "_launch_scheduler_processes",
                side_effect=_launch_sched,
            ),
            patch.object(
                engine_mod.Engine,
                "_launch_detokenizer_subprocesses",
                return_value=([], []),
            ),
            patch.object(engine_mod, "SubprocessWatchdog", return_value=fake_watchdog),
            patch.object(engine_mod.Engine, "_set_startup_time"),
            patch.object(
                engine_mod.envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN,
                "get",
                return_value=block_nonzero,
            ),
        ):
            return engine_mod.Engine._launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=lambda sa, pa: (fake_tm, MagicMock()),
                run_scheduler_process_func=lambda *a, **kw: None,
                run_detokenizer_process_func=lambda *a, **kw: None,
            )

    def test_launch_subprocesses_reserves_before_port_args_and_releases_on_errors(self):
        from sglang.srt.entrypoints import engine as engine_mod
        from sglang.srt.utils.network import get_free_port

        # 1) Leader reserves before PortArgs.init_new and hands socket on SchedulerInitResult.
        port = get_free_port()
        events = []
        orig_reserve = engine_mod.reserve_metrics_socket

        def _spy_reserve(host, p):
            events.append("reserve")
            return orig_reserve(host, p)

        def _on_port_args(_sa):
            events.append("port_args")
            # Already bound (non-listening -> ECONNREFUSED) before PortArgs.init_new runs.
            with self.assertRaises(ConnectionRefusedError):
                with socket.create_connection(("127.0.0.1", port), timeout=2):
                    pass

        sa = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=get_free_port(),
            enable_metrics=True,
            metrics_server_port=port,
        )
        with patch.object(
            engine_mod, "reserve_metrics_socket", side_effect=_spy_reserve
        ):
            res = self._run_launch_subprocesses_with_mocks(
                sa,
                on_port_args=_on_port_args,
                on_launch_schedulers=lambda _sa, _pa: events.append("schedulers"),
            )
        reserved_sock = res[3].reserved_metrics_socket
        try:
            self.assertEqual(events, ["reserve", "port_args", "schedulers"])
            self.assertIsNotNone(reserved_sock)
            self.assertEqual(reserved_sock.getsockname()[1], port)
            self.assertFalse(reserved_sock.get_inheritable())
        finally:
            if reserved_sock is not None:
                reserved_sock.close()

        # 2) Occupied port fails BEFORE PortArgs.init_new and BEFORE scheduler launch.
        called_after_reserve = []
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen(1)
            busy_port = holder.getsockname()[1]
            sa_busy = ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                host="127.0.0.1",
                port=get_free_port(),
                enable_metrics=True,
                metrics_server_port=busy_port,
            )
            with self.assertRaisesRegex(OSError, "--metrics-server-port"):
                self._run_launch_subprocesses_with_mocks(
                    sa_busy,
                    on_port_args=lambda _sa: called_after_reserve.append("port_args"),
                    on_launch_schedulers=lambda _sa, _pa: called_after_reserve.append(
                        "schedulers"
                    ),
                )
        self.assertEqual(called_after_reserve, [])

        # 3) Load failure after reservation releases the socket immediately.
        fail_port = get_free_port()
        sa_fail = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=get_free_port(),
            enable_metrics=True,
            metrics_server_port=fail_port,
        )

        def _boom(_sa, _pa):
            raise RuntimeError("simulated load failure")

        with self.assertRaisesRegex(RuntimeError, "simulated load failure"):
            self._run_launch_subprocesses_with_mocks(
                sa_fail, on_launch_schedulers=_boom
            )
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", fail_port))

        # 4) Non-blocking follower releases socket (Python API mode, no FD leak).
        f_port = get_free_port()
        sa_follower = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=get_free_port(),
            tp_size=2,
            nnodes=2,
            node_rank=1,
            dist_init_addr="127.0.0.1:29500",
            enable_metrics=True,
            metrics_server_port=f_port,
        )
        self._run_launch_subprocesses_with_mocks(sa_follower, block_nonzero=False)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", f_port))

        # 5) Blocking follower hands the pre-bound socket directly to dedicated_metrics_server.
        bf_port = get_free_port()
        sa_blocking_follower = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=get_free_port(),
            tp_size=2,
            nnodes=2,
            node_rank=1,
            dist_init_addr="127.0.0.1:29500",
            enable_metrics=True,
            metrics_server_port=bf_port,
        )
        seen_follower_kwargs = {}

        @contextmanager
        def _fake_dedicated(host, p, *, reserved_socket=None, **_kw):
            seen_follower_kwargs["host"] = host
            seen_follower_kwargs["port"] = p
            seen_follower_kwargs["reserved_socket"] = reserved_socket
            try:
                yield MagicMock()
            finally:
                if reserved_socket is not None:
                    reserved_socket.close()

        with (
            patch.object(engine_mod, "launch_dummy_health_check_server"),
            patch.object(
                engine_mod, "dedicated_metrics_server", side_effect=_fake_dedicated
            ),
            patch.object(engine_mod, "_block_until_follower_schedulers_exit"),
            patch.object(engine_mod.signal, "signal"),
        ):
            self._run_launch_subprocesses_with_mocks(
                sa_blocking_follower, block_nonzero=True
            )
        self.assertEqual(seen_follower_kwargs["port"], bf_port)
        self.assertIsNotNone(seen_follower_kwargs["reserved_socket"])
        self.assertEqual(seen_follower_kwargs["reserved_socket"].fileno(), -1)

        # 6) Python API Engine.__init__ closes any reserved_metrics_socket (no FD leak).
        api_port = get_free_port()
        api_sock = engine_mod.reserve_metrics_socket("127.0.0.1", api_port)
        api_init = engine_mod.SchedulerInitResult(
            scheduler_infos=[{"max_req_len": 128, "max_req_input_len": 128}],
            reserved_metrics_socket=api_sock,
        )
        fake_api_tm = MagicMock()
        with (
            patch.object(engine_mod.atexit, "register"),
            patch.object(engine_mod, "load_plugins"),
            patch.object(
                engine_mod.Engine,
                "_launch_subprocesses",
                return_value=(
                    fake_api_tm,
                    MagicMock(),
                    MagicMock(),
                    api_init,
                    None,
                    [],
                ),
            ),
        ):
            engine_mod.Engine(
                model_path="dummy",
                enable_metrics=True,
                metrics_server_port=api_port,
            )
        self.assertEqual(api_sock.fileno(), -1)
        self.assertIsNone(api_init.reserved_metrics_socket)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", api_port))

        # 7) Unset --metrics-server-port makes zero calls to reserve_metrics_socket.
        sa_unset = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=get_free_port(),
            enable_metrics=True,
            metrics_server_port=None,
        )
        with patch.object(engine_mod, "reserve_metrics_socket") as mock_reserve:
            res_unset = self._run_launch_subprocesses_with_mocks(sa_unset)
        mock_reserve.assert_not_called()
        self.assertIsNone(res_unset[3].reserved_metrics_socket)

    def test_rust_server_metrics_config_and_start_sites(self):
        from sglang.srt.entrypoints import engine as engine_mod
        from sglang.srt.entrypoints import http_server
        from sglang.srt.rust_server import config as rust_cfg
        from sglang.srt.utils.network import get_free_port

        # 1) _build_metrics_config toggles mount_metrics_route based on metrics_server_port.
        captured_configs = []

        class _FakeExt:
            @staticmethod
            def MetricsConfig(**kwargs):
                captured_configs.append(kwargs)
                return SimpleNamespace(**kwargs)

        multiproc_dir = tempfile.mkdtemp(prefix="rust_metrics_cfg_")
        try:
            for port_val, expected_mount in ((None, True), (9090, False)):
                reset_context()
                sa = ServerArgs(
                    model_path="dummy",
                    enable_metrics=True,
                    metrics_server_port=port_val,
                )
                sa.resolve_once()
                publish(sa, role="scheduler")
                with patch.dict(
                    os.environ, {"PROMETHEUS_MULTIPROC_DIR": multiproc_dir}
                ):
                    rust_cfg._build_metrics_config(_FakeExt)
                self.assertEqual(
                    captured_configs[-1]["mount_metrics_route"], expected_mount
                )
        finally:
            reset_context()
            os.rmdir(multiproc_dir)

        # 2) Leader Rust branch in launch_server starts dedicated_metrics_server with
        #    reserved_metrics_socket when set, and starts none when unset.
        for port_val in (get_free_port(), None):
            events = []
            sock = (
                engine_mod.reserve_metrics_socket("127.0.0.1", port_val)
                if port_val is not None
                else None
            )
            fake_init = engine_mod.SchedulerInitResult(
                scheduler_infos=[],
                block_until_scheduler_exits=lambda: events.append("wait"),
                reserved_metrics_socket=sock,
            )

            @contextmanager
            def _fake_dedicated(host, p, *, reserved_socket=None, **_kw):
                events.append(("metrics_start", host, p, reserved_socket))
                try:
                    yield MagicMock()
                finally:
                    events.append("metrics_stop")
                    if reserved_socket is not None:
                        reserved_socket.close()

            @contextmanager
            def _fake_sidecar(_hosts):
                events.append("sidecar_enter")
                try:
                    yield
                finally:
                    events.append("sidecar_exit")

            fake_obs = SimpleNamespace(
                enable_metrics=True, metrics_server_port=port_val
            )
            fake_serving = SimpleNamespace(host="127.0.0.1", port=30000)
            sa_rust = ServerArgs(
                model_path="dummy",
                host="127.0.0.1",
                port=30000,
                enable_metrics=True,
                metrics_server_port=port_val,
            )
            with (
                patch.object(
                    http_server.envs.SGLANG_RUST_SERVER, "get", return_value=True
                ),
                patch.object(
                    http_server.Engine,
                    "_launch_subprocesses",
                    return_value=(
                        None,
                        None,
                        SimpleNamespace(instance_id="r"),
                        fake_init,
                        None,
                        [],
                    ),
                ),
                patch.object(
                    http_server,
                    "get_parallel",
                    return_value=SimpleNamespace(node_rank=0),
                ),
                patch.object(http_server, "get_observability", return_value=fake_obs),
                patch.object(http_server, "get_serving", return_value=fake_serving),
                patch.object(http_server, "node_hosts_rust_server", return_value=True),
                patch.object(
                    http_server, "rust_server_sidecar", side_effect=_fake_sidecar
                ),
                patch.object(
                    http_server,
                    "dedicated_metrics_server",
                    side_effect=_fake_dedicated,
                ),
            ):
                http_server.launch_server(sa_rust)

            if port_val is not None:
                self.assertEqual(events[0][0], "metrics_start")
                self.assertEqual(events[0][2], port_val)
                self.assertIs(events[0][3], sock)
                self.assertEqual(
                    events[1:],
                    ["sidecar_enter", "wait", "sidecar_exit", "metrics_stop"],
                )
                self.assertEqual(sock.fileno(), -1)
            else:
                self.assertEqual(events, ["sidecar_enter", "wait", "sidecar_exit"])

        # 3) Follower with rust_server_owns_base_port=True still starts dedicated_metrics_server
        #    outside the Python dummy-health branch when set, and starts none when unset.
        for port_val in (get_free_port(), None):
            seen = []

            @contextmanager
            def _fake_follower_metrics(host, p, *, reserved_socket=None, **_kw):
                seen.append((host, p, reserved_socket))
                try:
                    yield MagicMock()
                finally:
                    if reserved_socket is not None:
                        reserved_socket.close()

            sa_f = ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                host="127.0.0.1",
                port=get_free_port(),
                tp_size=2,
                nnodes=2,
                node_rank=1,
                dist_init_addr="127.0.0.1:29500",
                enable_metrics=True,
                metrics_server_port=port_val,
            )
            with (
                patch.object(
                    engine_mod.envs.SGLANG_RUST_SERVER, "get", return_value=True
                ),
                patch.object(engine_mod, "node_hosts_rust_server", return_value=True),
                patch.object(
                    engine_mod, "launch_dummy_health_check_server"
                ) as mock_dummy,
                patch.object(
                    engine_mod,
                    "dedicated_metrics_server",
                    side_effect=_fake_follower_metrics,
                ),
                patch.object(engine_mod, "_block_until_follower_schedulers_exit"),
                patch.object(engine_mod.signal, "signal"),
            ):
                self._run_launch_subprocesses_with_mocks(sa_f, block_nonzero=True)

            mock_dummy.assert_not_called()
            if port_val is not None:
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][1], port_val)
                self.assertIsNotNone(seen[0][2])
                self.assertEqual(seen[0][2].fileno(), -1)
            else:
                self.assertEqual(seen, [])

        # 4) Rust multi-listener DP offset collisions (HTTP and gRPC) fail BEFORE
        #    reserve_metrics_socket, PortArgs.init_new, or scheduler launch; unset is a no-op.
        for label, grpc_port, bad_metrics_port, pattern in (
            ("http_offset_1", None, 30001, "Rust HTTP listener port"),
            ("grpc_offset_1", 50051, 50052, "Rust gRPC listener port"),
        ):
            with self.subTest(case=label):
                called_late = []
                sa_dp_rust = ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    host="127.0.0.1",
                    port=30000,
                    grpc_port=grpc_port,
                    tp_size=2,
                    attn_dp_size=2,
                    enable_metrics=True,
                    metrics_server_port=bad_metrics_port,
                )
                with (
                    patch.object(
                        engine_mod.envs.SGLANG_RUST_SERVER, "get", return_value=True
                    ),
                    patch.object(
                        engine_mod,
                        "reserve_metrics_socket",
                        side_effect=lambda *a, **kw: called_late.append("reserve"),
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, pattern):
                        self._run_launch_subprocesses_with_mocks(
                            sa_dp_rust,
                            on_port_args=lambda _sa: called_late.append("port_args"),
                            on_launch_schedulers=lambda _sa, _pa: called_late.append(
                                "schedulers"
                            ),
                        )
                self.assertEqual(called_late, [])

        # Unset metrics_server_port in the same multi-listener DP layout stays a no-op.
        sa_dp_rust_unset = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            host="127.0.0.1",
            port=30000,
            grpc_port=50051,
            tp_size=2,
            attn_dp_size=2,
            enable_metrics=True,
            metrics_server_port=None,
        )
        with (
            patch.object(engine_mod.envs.SGLANG_RUST_SERVER, "get", return_value=True),
            patch.object(engine_mod, "start_disagg_service_for_rust_server"),
            patch.object(engine_mod, "_rust_server_startup_time_sink"),
            patch.object(engine_mod.Engine, "_wait_for_rust_crash_dumps_on_sigquit"),
            patch.object(engine_mod, "reserve_metrics_socket") as mock_res,
        ):
            self._run_launch_subprocesses_with_mocks(sa_dp_rust_unset)
        mock_res.assert_not_called()

    def test_ray_launch_server_forwards_and_closes_reserved_metrics_socket(self):
        """ray.http_server.launch_server forwards reserved_metrics_socket and closes it in finally."""
        from sglang.srt.entrypoints import http_server as http_server_mod
        from sglang.srt.entrypoints.engine import SchedulerInitResult

        # The CPU runner has no ray; sglang.srt.ray only needs these names at
        # import time, and launch_server itself never calls into ray.
        ray_stubs = {}
        if importlib.util.find_spec("ray") is None:
            fake_ray = types.ModuleType("ray")
            fake_ray.remote = lambda obj: obj
            fake_util = types.ModuleType("ray.util")
            fake_pg = types.ModuleType("ray.util.placement_group")
            fake_pg.PlacementGroup = object
            fake_sched = types.ModuleType("ray.util.scheduling_strategies")
            fake_sched.PlacementGroupSchedulingStrategy = object
            ray_stubs = {
                "ray": fake_ray,
                "ray.util": fake_util,
                "ray.util.placement_group": fake_pg,
                "ray.util.scheduling_strategies": fake_sched,
            }
        with patch.dict(sys.modules, ray_stubs):
            self._check_ray_launch_server_forwards_and_closes_reserved_metrics_socket(
                http_server_mod, SchedulerInitResult
            )

    def _check_ray_launch_server_forwards_and_closes_reserved_metrics_socket(
        self, http_server_mod, SchedulerInitResult
    ):
        from sglang.srt.ray import engine as ray_engine_mod
        from sglang.srt.ray import http_server as ray_http_server_mod

        for raise_in_setup in (False, True):
            with self.subTest(raise_in_setup=raise_in_setup):
                metrics_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                metrics_sock.bind(("127.0.0.1", 0))
                seen = {}

                def fake_setup(*_args, **kwargs):
                    seen["reserved_metrics_socket"] = kwargs.get(
                        "reserved_metrics_socket"
                    )
                    if raise_in_setup:
                        raise RuntimeError("boom")

                init_res = SchedulerInitResult(
                    scheduler_infos=[{}], reserved_metrics_socket=metrics_sock
                )
                try:
                    with (
                        patch.object(
                            http_server_mod, "_reserve_http_socket", return_value=None
                        ),
                        patch.object(
                            http_server_mod,
                            "_setup_and_run_http_server",
                            side_effect=fake_setup,
                        ),
                        patch.object(
                            ray_engine_mod.RayEngine,
                            "_launch_subprocesses",
                            return_value=(None, None, None, init_res, None, []),
                        ),
                    ):
                        if raise_in_setup:
                            with self.assertRaisesRegex(RuntimeError, "boom"):
                                ray_http_server_mod.launch_server(MagicMock())
                        else:
                            ray_http_server_mod.launch_server(MagicMock())
                    self.assertIs(seen["reserved_metrics_socket"], metrics_sock)
                    self.assertEqual(metrics_sock.fileno(), -1)
                finally:
                    metrics_sock.close()


if __name__ == "__main__":
    unittest.main()
