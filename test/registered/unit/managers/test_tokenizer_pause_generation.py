"""Pause/resume must work before an HTTP tokenizer worker serves generation."""

import asyncio
import sys
import uuid
from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
import zmq
import zmq.asyncio

from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseContinueBroadcastReq,
    PauseGenerationReqInput,
    async_sock_send,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.utils import TypeBasedDispatcher
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("pause", [False, True])
def test_first_control_request_starts_broadcast_receiver(pause):
    async def run():
        worker = object.__new__(TokenizerManager)
        worker.is_pause_cond = asyncio.Condition()
        worker.is_pause = not pause
        worker._pause_continue_waiters = {}
        inbox = asyncio.Queue()
        receivers = []

        async def receive():
            broadcast = await inbox.get()
            await worker._apply_pause_continue_broadcast(broadcast)

        def start_receiver(_self):
            receivers.append(asyncio.create_task(receive()))

        def dispatch(_self, obj):
            inbox.put_nowait(
                PauseContinueBroadcastReq(
                    is_pause=isinstance(obj, PauseGenerationReqInput),
                    control_id=obj.control_id,
                )
            )

        worker.auto_create_handle_loop = MethodType(start_receiver, worker)
        worker._dispatch_to_scheduler = MethodType(dispatch, worker)
        request = (
            PauseGenerationReqInput(mode="retract")
            if pause
            else ContinueGenerationReqInput()
        )
        await asyncio.wait_for(
            worker._pause_continue_through_router(request), timeout=1
        )
        await asyncio.gather(*receivers)
        assert worker.is_pause is pause
        assert worker._pause_continue_waiters == {}

    asyncio.run(run())


def _make_zmq_worker(worker_in):
    worker = object.__new__(TokenizerManager)
    worker.is_pause_cond = asyncio.Condition()
    worker.is_pause = False
    worker._pause_continue_waiters = {}
    worker.recv_from_detokenizer = worker_in
    worker.soft_watchdog = SimpleNamespace(
        disable=lambda: nullcontext(),
        feed=lambda: None,
    )
    worker.last_receive_tstamp = 0.0
    worker._result_dispatcher = TypeBasedDispatcher(
        [
            (
                PauseContinueBroadcastReq,
                worker._handle_pause_continue_broadcast,
            ),
        ]
    )
    return worker


def test_queued_older_pause_broadcast_does_not_ack_subsequent_continue():
    """Production handle_loop must not resolve a continue waiter on an older pause."""

    async def run():
        context = zmq.asyncio.Context()
        endpoint = f"inproc://pause-continue-{uuid.uuid4().hex}"
        router_out = context.socket(zmq.PUSH)
        worker_in = context.socket(zmq.PULL)
        handle_task = None
        try:
            worker_in.bind(endpoint)
            router_out.connect(endpoint)

            worker = _make_zmq_worker(worker_in)
            dispatched = []

            def start_receiver(_self):
                nonlocal handle_task
                if handle_task is None:
                    handle_task = asyncio.create_task(worker.handle_loop())

            def dispatch(_self, obj):
                dispatched.append(obj)

            worker.auto_create_handle_loop = MethodType(start_receiver, worker)
            worker._dispatch_to_scheduler = MethodType(dispatch, worker)

            # Worker A paused earlier while worker B's receiver was still idle:
            # that older pause broadcast is already queued in worker B's socket.
            await async_sock_send(
                router_out,
                PauseContinueBroadcastReq(
                    is_pause=True,
                    control_id="worker-a-pause",
                ),
            )

            # Worker B now receives /continue_generation and starts handle_loop.
            continue_task = asyncio.create_task(
                worker._pause_continue_through_router(ContinueGenerationReqInput())
            )

            # Give handle_loop time to consume and apply the queued older pause.
            for _ in range(20):
                if worker.is_pause and dispatched:
                    break
                await asyncio.sleep(0.01)

            assert worker.is_pause is True
            assert len(dispatched) == 1
            assert not continue_task.done()

            # Once the router broadcasts the matching continue control_id,
            # worker B unpauses and resolves the continue request.
            await async_sock_send(
                router_out,
                PauseContinueBroadcastReq(
                    is_pause=False,
                    control_id=dispatched[0].control_id,
                ),
            )
            await asyncio.wait_for(continue_task, timeout=1)
            assert worker.is_pause is False
            assert worker._pause_continue_waiters == {}
        finally:
            if handle_task is not None:
                handle_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await handle_task
            router_out.close(linger=0)
            worker_in.close(linger=0)
            context.term()

    asyncio.run(run())


def test_overlapping_pause_and_continue_with_reused_caller_id_do_not_collide():
    """Overlapping calls supplying the same ID must get distinct internal waiters."""

    async def run():
        context = zmq.asyncio.Context()
        endpoint = f"inproc://pause-continue-overlap-{uuid.uuid4().hex}"
        router_out = context.socket(zmq.PUSH)
        worker_in = context.socket(zmq.PULL)
        handle_task = None
        try:
            worker_in.bind(endpoint)
            router_out.connect(endpoint)

            worker = _make_zmq_worker(worker_in)
            dispatched = []

            def start_receiver(_self):
                nonlocal handle_task
                if handle_task is None:
                    handle_task = asyncio.create_task(worker.handle_loop())

            def dispatch(_self, obj):
                dispatched.append(obj)

            worker.auto_create_handle_loop = MethodType(start_receiver, worker)
            worker._dispatch_to_scheduler = MethodType(dispatch, worker)

            # Both overlapping requests supply the exact same caller ID.
            pause_req = PauseGenerationReqInput(mode="retract", control_id="same-id")
            continue_req = ContinueGenerationReqInput(control_id="same-id")

            pause_task = asyncio.create_task(
                worker._pause_continue_through_router(pause_req)
            )
            continue_task = asyncio.create_task(
                worker._pause_continue_through_router(continue_req)
            )

            for _ in range(20):
                if len(dispatched) == 2:
                    break
                await asyncio.sleep(0.01)

            assert len(dispatched) == 2
            pause_id = dispatched[0].control_id
            continue_id = dispatched[1].control_id
            assert pause_id is not None and continue_id is not None
            assert pause_id != continue_id
            assert pause_id != "same-id" and continue_id != "same-id"
            assert len(worker._pause_continue_waiters) == 2

            # Pause broadcast arrives first: only pause_task resolves, continue_task waits.
            await async_sock_send(
                router_out,
                PauseContinueBroadcastReq(is_pause=True, control_id=pause_id),
            )
            await asyncio.wait_for(pause_task, timeout=1)
            assert worker.is_pause is True
            assert not continue_task.done()

            # Continue broadcast arrives next: continue_task resolves and unpauses worker.
            await async_sock_send(
                router_out,
                PauseContinueBroadcastReq(is_pause=False, control_id=continue_id),
            )
            await asyncio.wait_for(continue_task, timeout=1)
            assert worker.is_pause is False
            assert worker._pause_continue_waiters == {}
        finally:
            if handle_task is not None:
                handle_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await handle_task
            router_out.close(linger=0)
            worker_in.close(linger=0)
            context.term()

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
