"""Cancellation and writer-priority regressions for the asyncio reader/writer lock."""

import asyncio
import unittest

from sglang.srt.utils.aio_rwlock import RWLock
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRWLock(CustomTestCase):
    def test_cancel_notified_writer_wakes_reader(self):
        """A reader must progress when the last notified writer is cancelled."""

        async def run():
            lock = RWLock()
            await lock.acquire_writer()
            reader = asyncio.create_task(lock.acquire_reader())
            await asyncio.sleep(0)
            writer = asyncio.create_task(lock.acquire_writer())
            await asyncio.sleep(0)
            self.assertFalse(reader.done())
            self.assertFalse(writer.done())

            # Queue the reader's wakeup before the writer's cancellation cleanup.
            await lock.release_writer()
            writer.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await writer
            await asyncio.wait_for(reader, timeout=1)
            await lock.release_reader()
            self.assertFalse(await lock.is_locked())

        asyncio.run(run())

    def test_cancel_last_writer_allows_readers_to_join(self):
        """Cancelling the last writer allows new readers even while one holds the lock."""

        async def run():
            lock = RWLock()
            await lock.acquire_reader()
            writer = asyncio.create_task(lock.acquire_writer())
            await asyncio.sleep(0)
            reader = asyncio.create_task(lock.acquire_reader())
            await asyncio.sleep(0)
            self.assertFalse(reader.done())

            writer.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await writer
            await asyncio.wait_for(reader, timeout=1)
            await lock.release_reader()
            self.assertTrue(await lock.is_locked())
            await lock.release_reader()
            self.assertFalse(await lock.is_locked())

        asyncio.run(run())

    def test_cancel_one_writer_preserves_remaining_writer_priority(self):
        """A cancelled writer must not let readers bypass another waiting writer."""

        async def run():
            lock = RWLock()
            await lock.acquire_reader()
            cancelled = asyncio.create_task(lock.acquire_writer())
            await asyncio.sleep(0)
            writer = asyncio.create_task(lock.acquire_writer())
            await asyncio.sleep(0)
            reader = asyncio.create_task(lock.acquire_reader())
            await asyncio.sleep(0)

            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            await asyncio.sleep(0)
            self.assertFalse(reader.done())
            self.assertFalse(writer.done())
            await lock.release_reader()
            await asyncio.wait_for(writer, timeout=1)
            self.assertFalse(reader.done())
            await lock.release_writer()
            await asyncio.wait_for(reader, timeout=1)
            await lock.release_reader()
            self.assertFalse(await lock.is_locked())

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
