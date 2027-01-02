"""Cancellation and resource lifetimes for the shared multimodal worker harness."""

import asyncio
import gc
import threading
import unittest
import weakref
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


class _Media:
    def __init__(self, refs):
        refs.append(weakref.ref(self))


class TestRunMediaBatchCleanup(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    def setUp(self):
        super().setUp()
        # Automatic collection could hide a traceback cycle.
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)

    async def test_failure_releases_readers_and_sibling_frames(self):
        """A failed batch must not keep either reader or a successful result alive."""
        for path in ("direct", "admitted", "selection"):
            with self.subTest(path=path):
                await self._check_failed_batch(path)

    async def _check_failed_batch(self, path):
        refs = []

        def decode(reader, fail):
            if fail:
                raise ValueError("bad video")
            return _Media(refs)

        def select_admission(reader, fail):
            # A selection error reaches gather without a worker raising it.
            if path == "selection" and fail:
                raise ValueError("selection failed")
            return admission if path == "admitted" else None

        # One worker guarantees the first decode succeeds before the second runs.
        with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as admission:
            # assertRaises clears traceback frames and can mask retention.
            try:
                await run_media_batch(
                    pool,
                    decode,
                    [(_Media(refs), False), (_Media(refs), True)],
                    select_admission_executor=select_admission,
                )
            except ValueError as exc:
                expected = "selection failed" if path == "selection" else "bad video"
                self.assertEqual(str(exc), expected)
            else:
                self.fail("batch failure did not propagate")

        await asyncio.sleep(0)  # Release the event loop's last callback.
        self.assertEqual([ref() for ref in refs], [None, None, None])

    async def test_cancellation_releases_reader_and_frames(self):
        """Frames produced while draining a cancelled request must be freed."""
        refs = []
        started = threading.Event()
        release = threading.Event()

        def decode(reader):
            started.set()
            if not release.wait(3):
                raise TimeoutError("test did not release decode worker")
            return _Media(refs)

        with ThreadPoolExecutor(1) as pool:
            task = asyncio.create_task(run_media_batch(pool, decode, [(_Media(refs),)]))
            await _wait_thread_event(started)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            try:
                await task
            except asyncio.CancelledError:
                pass
            else:
                self.fail("cancellation did not propagate")
            del task

        await asyncio.sleep(0)
        self.assertEqual([ref() for ref in refs], [None, None])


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
