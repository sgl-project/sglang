"""Pause/resume must work before an HTTP tokenizer worker serves generation."""

import asyncio
import sys
from types import MethodType

import pytest

from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseContinueBroadcastReq,
    PauseGenerationReqInput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("pause", [False, True])
def test_first_control_request_starts_broadcast_receiver(pause):
    async def run():
        worker = object.__new__(TokenizerManager)
        worker.is_pause_cond = asyncio.Condition()
        worker.is_pause = not pause
        worker._pause_continue_future = None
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
                    is_pause=isinstance(obj, PauseGenerationReqInput)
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
        assert worker._pause_continue_future is None

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
