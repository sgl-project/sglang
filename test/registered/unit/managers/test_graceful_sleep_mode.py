"""Unit tests for graceful sleep mode draining and admission gating."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import fastapi

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.utils.aio_rwlock import RWLock
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeTokenizerManager(TokenizerControlMixin):
    def __init__(self, release_result=None):
        self.model_update_lock = RWLock()
        self._sleep_transition_lock = asyncio.Lock()
        self.release_calls = []
        self.resume_calls = []
        self._release_result = release_result or [
            ReleaseMemoryOccupationReqOutput(success=True, message="Success")
        ]

    def auto_create_handle_loop(self):
        return None

    async def release_memory_occupation_communicator(self, obj):
        self.release_calls.append(obj)
        return self._release_result

    async def resume_memory_occupation_communicator(self, obj):
        self.resume_calls.append(obj)
        return [SimpleNamespace(success=True)]


class TestGracefulSleepMode(unittest.IsolatedAsyncioTestCase):
    async def test_graceful_sleep_waits_for_inflight_and_resumes(self):
        tm = _FakeTokenizerManager()
        inflight_entered = asyncio.Event()
        allow_inflight_finish = asyncio.Event()
        events = []

        async def inflight_request():
            async with tm.model_update_lock.reader_lock:
                inflight_entered.set()
                await allow_inflight_finish.wait()
                events.append("inflight_done")

        req_task = asyncio.create_task(inflight_request())
        await inflight_entered.wait()

        sleep_task = asyncio.create_task(
            tm.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(graceful=True, drain_timeout_s=5.0)
            )
        )
        await asyncio.sleep(0.02)

        self.assertEqual(tm.sleep_state, "draining")
        self.assertTrue(tm.is_sleeping_or_draining())
        self.assertFalse(tm.is_sleeping())
        self.assertEqual(len(tm.release_calls), 0)

        allow_inflight_finish.set()
        await req_task
        await sleep_task

        self.assertEqual(events, ["inflight_done"])
        self.assertEqual(len(tm.release_calls), 1)
        self.assertEqual(tm.sleep_state, "sleeping")
        self.assertTrue(tm.is_sleeping())

        await tm.resume_memory_occupation(ResumeMemoryOccupationReqInput())
        self.assertEqual(tm.sleep_state, "active")
        self.assertFalse(tm.is_sleeping_or_draining())
        self.assertEqual(len(tm.resume_calls), 1)

    async def test_graceful_sleep_timeout_rolls_back_state_and_rwlock(self):
        tm = _FakeTokenizerManager()
        inflight_entered = asyncio.Event()
        allow_inflight_finish = asyncio.Event()

        async def stuck_request():
            async with tm.model_update_lock.reader_lock:
                inflight_entered.set()
                await allow_inflight_finish.wait()

        req_task = asyncio.create_task(stuck_request())
        await inflight_entered.wait()

        with self.assertRaises(fastapi.HTTPException) as ctx:
            await tm.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(graceful=True, drain_timeout_s=0.05)
            )

        self.assertEqual(ctx.exception.status_code, 504)
        self.assertEqual(tm.sleep_state, "active")
        self.assertEqual(len(tm.release_calls), 0)

        # Verify RWLock is not wedged after writer cancellation.
        async def probe_reader():
            async with tm.model_update_lock.reader_lock:
                return True

        self.assertTrue(await asyncio.wait_for(probe_reader(), timeout=0.5))

        allow_inflight_finish.set()
        await req_task

    async def test_graceful_sleep_rolls_back_on_scheduler_rejection(self):
        tm = _FakeTokenizerManager(
            release_result=[
                ReleaseMemoryOccupationReqOutput(
                    success=False, message="scheduler busy"
                )
            ]
        )
        with self.assertRaises(RuntimeError):
            await tm.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(graceful=True, drain_timeout_s=2.0)
            )
        self.assertEqual(tm.sleep_state, "active")

    async def test_non_graceful_default_backward_compatible(self):
        tm = _FakeTokenizerManager()
        await tm.release_memory_occupation(ReleaseMemoryOccupationReqInput())
        self.assertEqual(len(tm.release_calls), 1)
        self.assertEqual(tm.sleep_state, "sleeping")

    async def test_generate_request_rejects_with_503_when_draining_or_sleeping(self):
        tm = _FakeTokenizerManager()
        for draining, tags in ((True, frozenset()), (False, frozenset({"kv_cache"}))):
            tm._sleep_draining = draining
            tm._offloaded_tags = tags
            gen = TokenizerManager.generate_request(tm, GenerateReqInput(text="hi"))
            with self.assertRaises(fastapi.HTTPException) as ctx:
                await gen.__anext__()
            self.assertEqual(ctx.exception.status_code, 503)

    async def test_http_sleep_admission_gate_and_is_sleeping_endpoint(self):
        tm = _FakeTokenizerManager()
        tm._sleep_draining = True
        downstream_calls = []

        async def fake_app(scope, receive, send):
            downstream_calls.append(scope["path"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = http_server._SleepModeAdmissionMiddleware(fake_app)

        async def invoke(path):
            sent = []

            async def receive():
                return {"type": "http.request", "body": b""}

            async def send(msg):
                sent.append(msg)

            await middleware({"type": "http", "path": path}, receive, send)
            start = next(m for m in sent if m["type"] == "http.response.start")
            return start["status"]

        with patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=tm)
        ):
            # Inference paths must be rejected with 503 before streaming starts.
            for path in ("/v1/chat/completions", "/generate", "/encode"):
                self.assertEqual(await invoke(path), 503)
            self.assertEqual(downstream_calls, [])

            # Control and health endpoints must remain reachable.
            for path in ("/health", "/is_sleeping", "/resume_memory_occupation"):
                self.assertEqual(await invoke(path), 200)
            self.assertEqual(
                downstream_calls,
                ["/health", "/is_sleeping", "/resume_memory_occupation"],
            )

            # /is_sleeping reports exact state.
            resp = await http_server.is_sleeping()
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b'"is_sleeping":false', resp.body)
            self.assertIn(b'"sleep_state":"draining"', resp.body)

            tm._sleep_draining = False
            tm._offloaded_tags = frozenset({"kv_cache"})
            resp = await http_server.is_sleeping()
            self.assertIn(b'"is_sleeping":true', resp.body)
            self.assertIn(b'"sleep_state":"sleeping"', resp.body)

    def test_class_level_sleep_state_default_for_uninitialized_instance(self):
        tm = TokenizerManager.__new__(TokenizerManager)
        self.assertEqual(tm.sleep_state, "active")
        self.assertFalse(tm.is_sleeping())
        self.assertFalse(tm.is_sleeping_or_draining())

    async def test_staged_tags_release_and_resume_preserves_sleep_state(self):
        tm = _FakeTokenizerManager()
        await tm.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=["kv_cache"], graceful=True)
        )
        self.assertEqual(tm.sleep_state, "sleeping")

        # Releasing additional tags while already sleeping must not flip back to "draining".
        seen_states = []
        orig_comm = tm.release_memory_occupation_communicator

        async def spy_comm(obj):
            seen_states.append(tm.sleep_state)
            return await orig_comm(obj)

        tm.release_memory_occupation_communicator = spy_comm
        await tm.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=["weights"], graceful=True)
        )
        self.assertEqual(seen_states, ["sleeping"])
        self.assertEqual(tm.sleep_state, "sleeping")

        # Partial resume keeps server sleeping until all offloaded tags are resumed.
        await tm.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=["weights"])
        )
        self.assertEqual(tm.sleep_state, "sleeping")
        self.assertTrue(tm.is_sleeping_or_draining())

        await tm.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=["kv_cache"])
        )
        self.assertEqual(tm.sleep_state, "active")
        self.assertFalse(tm.is_sleeping_or_draining())

    async def test_post_dispatch_cancellation_does_not_rollback_to_active(self):
        tm = _FakeTokenizerManager()
        dispatched_evt = asyncio.Event()

        async def blocking_comm(obj):
            dispatched_evt.set()
            await asyncio.Future()

        tm.release_memory_occupation_communicator = blocking_comm

        task = asyncio.create_task(
            tm.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(graceful=True, drain_timeout_s=5.0)
            )
        )
        await dispatched_evt.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        # Must NOT roll back to "active" once release was dispatched to scheduler.
        self.assertEqual(tm.sleep_state, "sleeping")
        self.assertTrue(tm.is_sleeping_or_draining())

        # Explicit resume restores active state.
        await tm.resume_memory_occupation(ResumeMemoryOccupationReqInput())
        self.assertEqual(tm.sleep_state, "active")

    async def test_multi_worker_rejects_graceful_sleep(self):
        tm = _FakeTokenizerManager()
        tm.tokenizer_ipc_name = "ipc:///tmp/tokenizer-worker-0"
        with self.assertRaises(fastapi.HTTPException) as ctx:
            await tm.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(graceful=True)
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(tm.sleep_state, "active")
        self.assertEqual(len(tm.release_calls), 0)

        # Non-graceful path remains allowed.
        await tm.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(graceful=False)
        )
        self.assertEqual(tm.sleep_state, "sleeping")

    async def test_is_ready_and_health_generate_during_sleep(self):
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.gracefully_exit = False
        tm.is_pause = False
        tm.server_status = http_server.ServerStatus.Up
        self.assertTrue(tm.is_ready())

        for draining, tags in ((True, frozenset()), (False, frozenset({"kv_cache"}))):
            tm._sleep_draining = draining
            tm._offloaded_tags = tags
            self.assertFalse(tm.is_ready())
            fake_req = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
            with patch.object(
                http_server, "_global_state", SimpleNamespace(tokenizer_manager=tm)
            ):
                resp = await http_server.health_generate(fake_req)
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(tm.server_status, http_server.ServerStatus.Up)

        tm._sleep_draining = False
        tm._offloaded_tags = frozenset()
        self.assertTrue(tm.is_ready())

    async def test_middleware_allows_options_and_gates_extra_inference_routes(self):
        tm = _FakeTokenizerManager()
        tm._offloaded_tags = frozenset({"kv_cache"})
        downstream_calls = []

        async def fake_app(scope, receive, send):
            downstream_calls.append((scope.get("method"), scope["path"]))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = http_server._SleepModeAdmissionMiddleware(fake_app)

        async def invoke(method, path):
            sent = []

            async def receive():
                return {"type": "http.request", "body": b""}

            async def send(msg):
                sent.append(msg)

            await middleware(
                {"type": "http", "method": method, "path": path}, receive, send
            )
            start = next(m for m in sent if m["type"] == "http.response.start")
            return start["status"]

        with patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=tm)
        ):
            # CORS preflight OPTIONS must pass through.
            self.assertEqual(await invoke("OPTIONS", "/v1/chat/completions"), 200)
            self.assertEqual(downstream_calls, [("OPTIONS", "/v1/chat/completions")])

            # Additional inference routes must be gated with 503.
            for path in (
                "/v1/classify",
                "/v2/embed",
                "/v1/audio/transcriptions",
                "/v1/realtime",
                "/v1/decisions",
                "/invocations",
                "/vertex_generate",
                "/api/chat",
                "/api/generate",
            ):
                self.assertEqual(await invoke("POST", path), 503)

        # Verify _SleepModeAdmissionMiddleware is inner to CORSMiddleware (LIFO).
        mw_classes = [m.cls for m in http_server.app.user_middleware]
        self.assertGreater(
            mw_classes.index(http_server._SleepModeAdmissionMiddleware),
            mw_classes.index(http_server.CORSMiddleware),
        )


if __name__ == "__main__":
    unittest.main()
