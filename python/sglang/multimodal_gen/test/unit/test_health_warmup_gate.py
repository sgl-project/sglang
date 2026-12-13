"""Unit tests for diffusion server liveness and readiness endpoints.

`/liveness` reports HTTP availability independently of model warmup.
`/health` and `/health_generate` report readiness for inference traffic.
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import URLError

import psutil
import zmq.asyncio
from fastapi import FastAPI, Response

from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime import server_warmup
from sglang.multimodal_gen.runtime.disaggregation.orchestrator import DiffusionServer
from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.http_server import (
    health,
    health_generate,
    liveness,
)
from sglang.multimodal_gen.runtime.scheduler_client import AsyncSchedulerClient
from sglang.multimodal_gen.runtime.utils.vision import load_image
from sglang.multimodal_gen.test.server.test_server_common import (
    _case_warmup_sampling_params,
)
from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
from sglang.test.test_utils import CustomTestCase


def _make_request(warmup_done) -> SimpleNamespace:
    state = SimpleNamespace(
        server_warmup_done=warmup_done,
        worker_processes=[],
        disagg_server=None,
        broker_task=None,
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


class TestHealthWarmupGate(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def test_worker_death_during_warmup_aborts_startup(self):
        """#51188: a dead scheduler must never pass the synthetic warmup gate."""
        send_signal = os.kill
        for outcome in ("exception", "error", "success", "healthy_error"):
            with self.subTest(outcome=outcome):
                client = AsyncSchedulerClient()
                args = SimpleNamespace(
                    pipeline_config=SimpleNamespace(task_type=ModelTaskType.T2V),
                    performance_mode="manual",
                    warmup_mode="server",
                    warmup_resolutions=None,
                    scheduler_endpoints=["unused"],
                    progress_endpoint=None,
                    cancel_endpoint=None,
                    prompt_enhancer_config=None,
                    log_requests=False,
                    log_requests_level=0,
                    log_requests_format="text",
                    log_requests_target=None,
                )
                aborted = asyncio.Event()

                async def broker(_):
                    await asyncio.Future()

                async def forward(*_, **__):
                    if outcome != "healthy_error":
                        worker.kill()
                        worker.wait(timeout=5)
                    if outcome == "exception":
                        # Exercise failure propagation from the existing monitor.
                        await http_server._monitor_backend(app)
                        raise RuntimeError(client.failure_reason)
                    return SimpleNamespace(
                        error=None if outcome == "success" else "unsupported probe"
                    )

                with (
                    subprocess.Popen(
                        [sys.executable, "-c", "import time; time.sleep(60)"]
                    ) as worker,
                    mock.patch.object(http_server, "async_scheduler_client", client),
                    mock.patch.object(client, "forward", side_effect=forward) as probe,
                    mock.patch.object(http_server, "run_zeromq_broker", broker),
                    mock.patch.object(
                        http_server, "_wait_until_http_live", mock.AsyncMock()
                    ),
                    mock.patch.object(
                        http_server,
                        "should_run_synthetic_server_warmup",
                        return_value=True,
                    ),
                    mock.patch.object(
                        server_warmup,
                        "build_client_warmup_reqs",
                        return_value=[object()],
                    ),
                    mock.patch.object(
                        http_server.os,
                        "kill",
                        side_effect=lambda pid, sig: (
                            aborted.set()
                            if pid == os.getpid()
                            else send_signal(pid, sig)
                        ),
                    ),
                ):
                    app = FastAPI()
                    app.state.server_args = args
                    app.state.worker_processes = [psutil.Process(worker.pid)]
                    app.state.disagg_server = None
                    app.state.broker_task = None
                    try:
                        async with http_server.lifespan(app):

                            async def wait_for_startup():
                                while not (
                                    aborted.is_set()
                                    or app.state.server_warmup_done.is_set()
                                ):
                                    await asyncio.sleep(0)

                            await asyncio.wait_for(wait_for_startup(), 5)
                            probe.assert_awaited_once()
                            ready = app.state.server_warmup_done.is_set()
                            response = await health(SimpleNamespace(app=app))
                            if outcome == "healthy_error":
                                self.assertTrue(ready)
                                self.assertTrue(aborted.is_set())
                                self.assertEqual(response.status_code, 503)
                                self.assertIn(
                                    "unsupported probe", client.failure_reason
                                )
                            else:
                                self.assertTrue(
                                    ready
                                )  # warmup_done wakes in-flight waiters on failure
                                self.assertTrue(aborted.is_set())
                                self.assertIn("Scheduler worker", client.failure_reason)
                                self.assertEqual(response.status_code, 503)
                                self.assertIn("cgroup", client.failure_reason)
                                self.assertEqual(
                                    json.loads(response.body), {"status": "unhealthy"}
                                )
                    finally:
                        if worker.poll() is None:
                            worker.terminate()
                            worker.wait(timeout=5)

    async def test_router_exit_fails_pending_requests_without_rpc_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            endpoint = f"ipc://{directory}/frontend"
            router = DiffusionServer(
                frontend_endpoint=endpoint,
                encoder_work_endpoints=[],
                denoiser_work_endpoints=[f"ipc://{directory}/denoiser-work"],
                decoder_work_endpoints=[],
                encoder_result_endpoint=f"ipc://{directory}/encoder",
                denoiser_result_endpoint=f"ipc://{directory}/denoiser",
                decoder_result_endpoint=f"ipc://{directory}/decoder",
            )
            client = AsyncSchedulerClient()
            client.context = zmq.asyncio.Context()
            client.server_args = SimpleNamespace(scheduler_rpc_timeout=None)
            request = _make_request(asyncio.Event())
            request.app.state.server_warmup_done.set()
            request.app.state.disagg_server = router
            task = None
            try:
                router.start()
                self.assertTrue(await asyncio.to_thread(router.wait_ready, 5))
                with mock.patch.object(http_server, "async_scheduler_client", client):
                    self.assertEqual(await health(request), {"status": "ok"})
                    with mock.patch.object(
                        router,
                        "_handle_client_request",
                        side_effect=RuntimeError("injected routing failure"),
                    ):
                        task = asyncio.create_task(
                            client._forward_one(endpoint, {"method": "ping"}, None)
                        )
                        await asyncio.to_thread(router._thread.join, 5)
                    self.assertFalse(router._thread.is_alive())
                    self.assertEqual((await health(request)).status_code, 503)
                    await asyncio.wait_for(http_server._monitor_backend(request.app), 5)
                    with self.assertRaisesRegex(RuntimeError, "restart the server"):
                        await asyncio.wait_for(task, 5)
                    self.assertFalse(client._pending_requests)
                    self.assertEqual(await liveness(), {"status": "ok"})
            finally:
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                router.stop()
                client.close()

    async def test_exited_broker_is_unready(self):
        client = AsyncSchedulerClient()
        with zmq.Context() as context, context.socket(zmq.REP) as occupied:
            port = occupied.bind_to_random_port("tcp://127.0.0.1")
            args = SimpleNamespace(
                enable_metrics=False,
                media_gateway_key_file=None,
                api_key=None,
                admin_api_key=None,
                warmup_mode="off",
                progress_endpoint=None,
                cancel_endpoint=None,
                broker_port=port,
                prompt_enhancer_config=None,
                log_requests=False,
                log_requests_level=0,
                log_requests_format="text",
                log_requests_target=None,
                pipeline_config=mock.Mock(
                    supports_action_endpoint=lambda: False,
                    supports_openpi_endpoint=lambda: False,
                ),
            )
            with mock.patch.object(http_server, "async_scheduler_client", client):
                app = http_server.create_app(args)
                async with http_server.lifespan(app):
                    deadline = asyncio.get_running_loop().time() + 5
                    while client.failure_reason is None:
                        self.assertLess(asyncio.get_running_loop().time(), deadline)
                        await asyncio.sleep(0.01)
                    self.assertIn("broker", client.failure_reason)
                    async with http_server.httpx.AsyncClient(
                        transport=http_server.httpx.ASGITransport(app=app),
                        base_url="http://test",
                    ) as http:
                        self.assertEqual((await http.get("/health")).status_code, 503)
                        self.assertEqual((await http.get("/liveness")).status_code, 200)
                        self.assertEqual(
                            (await http.post("/v1/videos")).status_code, 503
                        )
                self.assertIsNone(client.context)

    async def test_worker_monitor_rejects_posts_but_preserves_completed_results(self):
        client = AsyncSchedulerClient()
        args = SimpleNamespace(
            enable_metrics=False,
            media_gateway_key_file=None,
            api_key=None,
            admin_api_key=None,
            pipeline_config=mock.Mock(
                supports_action_endpoint=lambda: False,
                supports_openpi_endpoint=lambda: False,
            ),
        )
        with (
            subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"]
            ) as worker,
            mock.patch.object(http_server, "async_scheduler_client", client),
        ):
            app = http_server.create_app(args, worker_pids=(worker.pid,))
            app.state.server_warmup_done = asyncio.Event()
            app.state.server_warmup_done.set()
            app.add_api_route("/completed", lambda: {"result": "saved"})
            worker.kill()
            worker.wait(timeout=5)
            await asyncio.wait_for(http_server._monitor_backend(app), timeout=5)
            async with http_server.httpx.AsyncClient(
                transport=http_server.httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http:
                self.assertEqual((await http.get("/health")).status_code, 503)
                self.assertEqual((await http.get("/liveness")).status_code, 200)
                self.assertEqual((await http.post("/v1/videos")).status_code, 503)
                self.assertEqual(
                    (await http.get("/completed")).json(), {"result": "saved"}
                )

    async def test_recovered_oom_requires_a_full_warmup_before_ready(self):
        for final_error in (None, RuntimeError("still out of memory")):
            with self.subTest(final_error=final_error):
                client = AsyncSchedulerClient()
                done = asyncio.Event()
                args = SimpleNamespace(
                    warmup_resolutions=None, performance_mode="manual"
                )
                app = SimpleNamespace(
                    state=SimpleNamespace(server_args=args, server_warmup_done=done)
                )
                warm = mock.AsyncMock(
                    side_effect=[
                        http_server.AutoResidencyProbeOOM("CUDA out of memory"),
                        final_error,
                    ]
                )
                with (
                    mock.patch.object(http_server, "async_scheduler_client", client),
                    mock.patch.object(
                        http_server, "_backend_failure", return_value=None
                    ),
                    mock.patch.object(
                        http_server,
                        "should_run_synthetic_server_warmup",
                        return_value=True,
                    ),
                    mock.patch.object(
                        http_server,
                        "_wait_until_http_live",
                        new_callable=mock.AsyncMock,
                    ),
                    mock.patch.object(http_server, "run_async_client_warmup", warm),
                    mock.patch.object(
                        http_server,
                        "maybe_apply_auto_residency",
                        new_callable=mock.AsyncMock,
                    ) as adjust,
                    mock.patch.object(http_server.os, "kill") as kill,
                ):
                    await http_server._run_server_warmup_after_http_live(app)
                adjust.assert_awaited_once_with(args, client.forward)
                self.assertEqual(warm.await_count, 2)
                self.assertTrue(warm.await_args.kwargs["rewarm"])
                self.assertEqual(kill.called, final_error is not None)
                self.assertEqual(client.failure_reason is None, final_error is None)
                self.assertTrue(done.is_set())

    async def test_failed_warmup_reports_the_error_and_refuses_held_posts(self):
        client = AsyncSchedulerClient()
        args = SimpleNamespace(
            enable_metrics=False,
            performance_mode="manual",
            media_gateway_key_file=None,
            api_key=None,
            admin_api_key=None,
            pipeline_config=mock.Mock(
                supports_action_endpoint=lambda: False,
                supports_openpi_endpoint=lambda: False,
            ),
        )
        with (
            mock.patch.object(http_server, "async_scheduler_client", client),
            mock.patch.object(http_server, "_wait_until_http_live", mock.AsyncMock()),
            mock.patch.object(
                http_server, "should_run_synthetic_server_warmup", return_value=True
            ),
            mock.patch.object(
                http_server,
                "run_async_client_warmup",
                mock.AsyncMock(side_effect=RuntimeError("injected failure")),
            ),
            mock.patch.object(http_server.os, "kill") as kill,
        ):
            app = http_server.create_app(args)
            app.state.server_warmup_done = asyncio.Event()
            async with http_server.httpx.AsyncClient(
                transport=http_server.httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http:
                held = asyncio.create_task(http.post("/v1/videos"))
                await asyncio.sleep(0.05)
                self.assertFalse(held.done())

                await http_server._run_server_warmup_after_http_live(app)

                kill.assert_called_once_with(os.getpid(), signal.SIGTERM)
                # held requests are released, to be refused, so shutdown can finish
                response = await asyncio.wait_for(held, 5)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(
                    client.failure_reason, "Server warmup failed: injected failure"
                )
                self.assertEqual(
                    response.json(), {"error": "Inference backend unavailable"}
                )
                response = await http.get("/health")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(
                    response.json(),
                    {"status": "unhealthy"},
                )

    async def test_waiting_models_request_wakes_with_503_on_warmup_failure(self):
        client = AsyncSchedulerClient()
        args = SimpleNamespace(
            enable_metrics=False,
            media_gateway_key_file=None,
            api_key=None,
            admin_api_key=None,
            pipeline_config=mock.Mock(
                supports_action_endpoint=lambda: False,
                supports_openpi_endpoint=lambda: False,
            ),
        )
        with mock.patch.object(http_server, "async_scheduler_client", client):
            app = http_server.create_app(args)
            warmup_done = asyncio.Event()
            app.state.server_warmup_done = warmup_done
            async with http_server.httpx.AsyncClient(
                transport=http_server.httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http:
                req_task = asyncio.create_task(http.get("/v1/models"))
                await asyncio.sleep(0.01)
                self.assertFalse(req_task.done())

                client.mark_failed("Scheduler worker exited; restart the server.")
                warmup_done.set()

                resp = await asyncio.wait_for(req_task, timeout=5)
                self.assertEqual(resp.status_code, 503)
                self.assertIn("Scheduler worker", client.failure_reason)
                self.assertEqual(
                    resp.json(), {"error": "Inference backend unavailable"}
                )

    async def test_liveness_returns_200_before_warmup(self):
        self.assertEqual(await liveness(), {"status": "ok"})

    async def test_health_returns_503_before_warmup(self):
        warmup_done = asyncio.Event()
        resp = await health(_make_request(warmup_done))
        self.assertEqual(resp.status_code, 503)

    async def test_health_returns_200_after_warmup(self):
        warmup_done = asyncio.Event()
        warmup_done.set()
        resp = await health(_make_request(warmup_done))
        self.assertEqual(resp, {"status": "ok"})

    async def test_health_generate_returns_503_before_warmup(self):
        warmup_done = asyncio.Event()
        resp = await health_generate(_make_request(warmup_done))
        self.assertEqual(resp.status_code, 503)

    async def test_health_generate_returns_200_after_warmup(self):
        warmup_done = asyncio.Event()
        warmup_done.set()
        resp = await health_generate(_make_request(warmup_done))
        self.assertEqual(resp, {"status": "ok"})

    @unittest.skipUnless(sys.platform == "linux", "requires waitid WNOWAIT")
    async def test_exited_worker_is_unready_before_and_after_reaping(self):
        """A dead replica must not remain ready just because warmup completed."""
        warmup_done = asyncio.Event()
        warmup_done.set()
        request = _make_request(warmup_done)
        with subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"]
        ) as worker:
            # Another live replica must not hide the dead one.
            request.app.state.worker_processes = [
                psutil.Process(os.getpid()),
                psutil.Process(worker.pid),
            ]
            self.assertEqual(await health(request), {"status": "ok"})
            worker.kill()
            await asyncio.to_thread(
                os.waitid, os.P_PID, worker.pid, os.WEXITED | os.WNOWAIT
            )
            for reaped in (False, True):
                if reaped:
                    worker.wait(timeout=5)
                for endpoint in (health, health_generate):
                    response = await endpoint(request)
                    self.assertIsInstance(response, Response)
                    self.assertEqual(response.status_code, 503)
                self.assertEqual(await liveness(), {"status": "ok"})


class TestRouteModelPrebuild(unittest.TestCase):
    def _app(self):
        from fastapi import APIRouter, FastAPI
        from pydantic import BaseModel

        class Body(BaseModel):
            value: int

        router = APIRouter()

        @router.post("/thing")
        async def thing(body: Body) -> Body:
            return body

        app = FastAPI()
        app.include_router(router)
        return app

    def test_prebuild_resolves_route_models_before_the_first_request(self):
        app = self._app()
        self.assertIsNone(app.openapi_schema)
        http_server.build_route_request_models(app)
        self.assertIn("/thing", app.openapi_schema["paths"])

    def test_prebuild_failure_does_not_break_startup(self):
        app = self._app()
        with mock.patch.object(app, "openapi", side_effect=RuntimeError("bad schema")):
            http_server.build_route_request_models(app)
        self.assertIsNone(app.openapi_schema)


class _FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class _FakeAsyncClient:
    def __init__(self, status_codes: list[int]):
        self._status_codes = iter(status_codes)
        self.get_calls = 0
        self.urls = []

    def __call__(self, *args, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def get(self, url, timeout=None):
        self.get_calls += 1
        self.urls.append(url)
        return _FakeResponse(next(self._status_codes))


class TestWaitUntilHttpLive(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_liveness_200(self):
        fake_client = _FakeAsyncClient([503, 200])
        server_args = SimpleNamespace(url=lambda: "http://127.0.0.1:11000")
        with (
            mock.patch.object(http_server.httpx, "AsyncClient", fake_client),
            mock.patch.object(http_server.asyncio, "sleep", mock.AsyncMock()),
        ):
            await asyncio.wait_for(
                http_server._wait_until_http_live(server_args), timeout=5.0
            )
        self.assertEqual(fake_client.get_calls, 2)
        self.assertEqual(fake_client.urls, ["http://127.0.0.1:11000/liveness"] * 2)


class _ReadyResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _RunningProcess:
    returncode = None

    def poll(self):
        return None


class TestServerManagerReadiness(unittest.TestCase):
    def test_image_case_warmup_uses_one_frame_for_omni_model(self):
        case = SimpleNamespace(
            server_args=SimpleNamespace(modality="image"),
            sampling_params=SimpleNamespace(
                output_size="832x480",
                num_frames=None,
                fps=None,
                seconds=1,
                num_outputs_per_prompt=1,
                image_path=None,
                extras={"num_inference_steps": 35},
            ),
        )

        with mock.patch(
            "sglang.multimodal_gen.test.server.test_server_common."
            "get_sampling_param_field_names_for_server_args",
            return_value=frozenset({"num_inference_steps"}),
        ):
            self.assertEqual(
                _case_warmup_sampling_params(case),
                {
                    "width": 832,
                    "height": 480,
                    "num_frames": 1,
                    "num_inference_steps": 35,
                },
            )

    def test_image_case_warmup_keeps_explicit_frames_and_inputs(self):
        case = SimpleNamespace(
            server_args=SimpleNamespace(modality="image"),
            sampling_params=SimpleNamespace(
                output_size="1024x1024",
                num_frames=4,
                fps=None,
                seconds=1,
                num_outputs_per_prompt=2,
                image_path=["first.png", "second.png"],
                extras={"enable_upscaling": True, "test_only": "ignored"},
            ),
        )

        with mock.patch(
            "sglang.multimodal_gen.test.server.test_server_common."
            "get_sampling_param_field_names_for_server_args",
            return_value=frozenset({"enable_upscaling"}),
        ):
            params = _case_warmup_sampling_params(case)
            self.assertEqual(
                params,
                {
                    "width": 1024,
                    "height": 1024,
                    "num_frames": 4,
                    "num_outputs_per_prompt": 2,
                    "image_path": [server_warmup.MINIMUM_PICTURE_BASE64_FOR_WARMUP] * 2,
                    "enable_upscaling": True,
                },
            )
        for source in params["image_path"]:
            self.assertEqual(load_image(source).size, (64, 64))

    def test_video_case_warmup_matches_endpoint_default_fps(self):
        case = SimpleNamespace(
            server_args=SimpleNamespace(modality="video"),
            sampling_params=SimpleNamespace(
                output_size="",
                num_frames=None,
                fps=None,
                seconds=2,
                num_outputs_per_prompt=1,
                image_path=None,
                extras={},
            ),
        )

        with mock.patch(
            "sglang.multimodal_gen.test.server.test_server_common."
            "get_sampling_param_field_names_for_server_args",
            return_value=frozenset(),
        ):
            self.assertEqual(
                _case_warmup_sampling_params(case),
                {"num_frames": 48},
            )

    def test_waits_for_health_after_http_startup(self):
        manager = ServerManager("test-model", port=11000, wait_deadline=1)
        with tempfile.TemporaryDirectory() as temp_dir:
            stdout_path = Path(temp_dir) / "server.log"
            stdout_path.write_text("Application startup complete.\n", encoding="utf-8")
            with (
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.urlopen",
                    side_effect=[URLError("warming up"), _ReadyResponse()],
                ) as health_request,
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.time.sleep"
                ),
            ):
                manager._wait_for_ready(_RunningProcess(), stdout_path)

        self.assertEqual(health_request.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in health_request.call_args_list],
            ["http://127.0.0.1:11000/health"] * 2,
        )

    def test_start_preserves_quoted_args_and_cleans_up_on_readiness_failure(self):
        warmup = '{"height":720,"width":1280}'
        manager = ServerManager(
            "test-model",
            port=11000,
            wait_deadline=1,
            extra_args=f"--warmup-sampling-params '{warmup}'",
        )
        process = SimpleNamespace(pid=123, stdout=None)

        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = Path(temp_dir)
            with (
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.prepare_perf_log",
                    return_value=(log_dir, log_dir / "perf.jsonl"),
                ),
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.subprocess.Popen",
                    return_value=process,
                ) as subprocess_popen,
                mock.patch.object(
                    manager,
                    "_wait_for_ready",
                    side_effect=TimeoutError("startup timed out"),
                ),
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.kill_process_tree"
                ) as kill_process,
                mock.patch(
                    "sglang.multimodal_gen.test.server.test_server_utils.time.sleep"
                ),
            ):
                with self.assertRaisesRegex(TimeoutError, "startup timed out"):
                    manager.start()

        kill_process.assert_called_once_with(123)
        command = subprocess_popen.call_args.args[0]
        self.assertEqual(command[command.index("--warmup-sampling-params") + 1], warmup)


if __name__ == "__main__":
    unittest.main()
