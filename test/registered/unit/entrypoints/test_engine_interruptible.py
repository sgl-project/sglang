"""An interrupted Engine call cancels only that call; the engine's handle-loop task keeps running and the next call returns."""

import asyncio
import os
import signal
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.engine import Engine
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEngineInterruptible(CustomTestCase):
    def test_sigint_cancels_call_and_keeps_loop_task_alive(self):
        loop = asyncio.new_event_loop()
        sent = asyncio.Event()

        async def handle_loop():
            while True:
                await asyncio.sleep(0.005)
                if not sent.is_set():
                    sent.set()
                    os.kill(os.getpid(), signal.SIGINT)

        async def long_call():
            await asyncio.Event().wait()

        async def next_call():
            return "ok"

        handle = loop.create_task(handle_loop())
        engine = SimpleNamespace(loop=loop)
        previous = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with self.assertRaises(KeyboardInterrupt):
                Engine._run_interruptible(engine, long_call())
            self.assertFalse(handle.done())
            self.assertEqual(Engine._run_interruptible(engine, next_call()), "ok")
            self.assertFalse(handle.done())
        finally:
            signal.signal(signal.SIGINT, previous)
            handle.cancel()
            loop.run_until_complete(asyncio.gather(handle, return_exceptions=True))
            loop.close()


if __name__ == "__main__":
    unittest.main()
