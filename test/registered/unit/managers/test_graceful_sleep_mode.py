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
        self.sleep_state = "active"
        self._sleep_transition_lock = asyncio.Lock()
        self.release_calls = []
        self.resume_calls = []
        self._release_result = release_result or [
            ReleaseMemoryOccupationReqOutput(success=True, message="Success")
        ]

    def auto_create_handle_loop(self):
        return None

    def is_sleeping(self) -> bool:
        return self.sleep_state == "sleeping"

    def is_sleeping_or_draining(self) -> bool:
        return self.sleep_state in ("draining", "sleeping")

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
        for state in ("draining", "sleeping"):
            tm.sleep_state = state
            gen = TokenizerManager.generate_request(tm, GenerateReqInput(text="hi"))
            with self.assertRaises(fastapi.HTTPException) as ctx:
                await gen.__anext__()
            self.assertEqual(ctx.exception.status_code, 503)

    async def test_http_sleep_admission_gate_and_is_sleeping_endpoint(self):
        tm = _FakeTokenizerManager()
        tm.sleep_state = "draining"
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

            tm.sleep_state = "sleeping"
            resp = await http_server.is_sleeping()
            self.assertIn(b'"is_sleeping":true', resp.body)
            self.assertIn(b'"sleep_state":"sleeping"', resp.body)

    def test_class_level_sleep_state_default_for_uninitialized_instance(self):
        tm = TokenizerManager.__new__(TokenizerManager)
        self.assertEqual(tm.sleep_state, "active")
        self.assertFalse(tm.is_sleeping())
        self.assertFalse(tm.is_sleeping_or_draining())


if __name__ == "__main__":
    unittest.main()
