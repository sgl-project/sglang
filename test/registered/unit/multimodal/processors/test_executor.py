"""Cancellation contracts for the shared multimodal worker harness."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from sglang.srt.multimodal.processors.executor import run_media_batch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


async def _wait_thread_event(event):
    async with asyncio.timeout(3):
        while not event.is_set():
            await asyncio.sleep(0)


class _TrackingExecutor(ThreadPoolExecutor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.submitted = threading.Event()

    def submit(self, *args, **kwargs):
        future = super().submit(*args, **kwargs)
        self.submitted.set()
        return future


class TestRunMediaBatchCancellation(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def test_cancellation_removes_queued_inner_decode(self):
        """A request cancelled after admission must not later decode queued media."""
        release_worker = threading.Event()
        decode_called = threading.Event()
        decode_executor = _TrackingExecutor(max_workers=1)
        admission_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(decode_executor.shutdown)
        self.addCleanup(admission_executor.shutdown)
        self.addCleanup(release_worker.set)
        blocker = decode_executor.submit(release_worker.wait)
        decode_executor.submitted.clear()

        task = asyncio.create_task(
            run_media_batch(
                decode_executor,
                lambda _: decode_called.set(),
                [(object(),)],
                select_admission_executor=lambda _: admission_executor,
            )
        )
        await _wait_thread_event(decode_executor.submitted)
        task.cancel()
        done, _ = await asyncio.wait((task,), timeout=3)
        self.assertIn(task, done)
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(decode_called.is_set())
        self.assertFalse(blocker.done())

        # The cancelled decode left the queue without waiting for the worker.
        release_worker.set()
        blocker.result(timeout=3)
        self.assertFalse(decode_called.is_set())

    async def test_cancellation_waits_for_running_inner_decode(self):
        """Reader cleanup must wait until an already-running native decode exits."""
        started = threading.Event()
        release_decode = threading.Event()
        order = []
        decode_executor = ThreadPoolExecutor(max_workers=1)
        admission_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(decode_executor.shutdown)
        self.addCleanup(admission_executor.shutdown)
        self.addCleanup(release_decode.set)

        def decode(_):
            order.append("decode-start")
            started.set()
            if not release_decode.wait(3):
                raise TimeoutError("test did not release decode worker")
            order.append("decode-end")

        async def request():
            try:
                await run_media_batch(
                    decode_executor,
                    decode,
                    [(object(),)],
                    select_admission_executor=lambda _: admission_executor,
                )
            finally:
                order.append("reader-cleanup")

        task = asyncio.create_task(request())
        await _wait_thread_event(started)
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertEqual(order, ["decode-start"])
        release_decode.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        self.assertEqual(order, ["decode-start", "decode-end", "reader-cleanup"])


if __name__ == "__main__":
    unittest.main()
