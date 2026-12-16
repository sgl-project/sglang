"""Unit tests for FanOutCommunicator -- no server, no model loading."""

import asyncio
import unittest

from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestQueueingCall(CustomTestCase):
    def test_concurrent_caller_cannot_bypass_queue(self):
        """A new caller arriving in the wakeup window must not overtake a
        queued caller (this interleaving used to raise AssertionError and
        return 500 on concurrent /server_info requests)."""

        async def scenario():
            sent = []
            comm = FanOutCommunicator(send=sent.append, fan_out=1, mode="queueing")

            # A in-flight, B queued behind it.
            task_a = asyncio.create_task(comm("A"))
            await asyncio.sleep(0)
            task_b = asyncio.create_task(comm("B"))
            await asyncio.sleep(0)

            # Complete A, then create C before A's wakeup runs, so C's first
            # step lands between A's cleanup and B's wakeup.
            comm.handle_recv("resp-A")
            task_c = asyncio.create_task(comm("C"))

            # Drive to completion: feed a response whenever one is in flight.
            tasks = [task_a, task_b, task_c]
            for _ in range(100):
                if all(t.done() for t in tasks):
                    break
                if comm._result_event is not None and not comm._result_event.is_set():
                    comm.handle_recv(f"resp-{len(sent)}")
                await asyncio.sleep(0)

            # All callers complete without error, in strict FIFO order.
            await asyncio.gather(*tasks)
            self.assertEqual(sent, ["A", "B", "C"])

        asyncio.run(scenario())

    def test_cancelled_call_reply_does_not_complete_next_call(self):
        """A reply still in flight when its caller is cancelled must be
        discarded, not handed to the next queued caller as its result."""

        async def scenario():
            sent = []
            comm = FanOutCommunicator(send=sent.append, fan_out=1, mode="queueing")

            first = asyncio.create_task(comm("before"))
            await asyncio.sleep(0)
            second = asyncio.create_task(comm("after"))
            await asyncio.sleep(0)

            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            await asyncio.sleep(0)
            self.assertEqual(sent, ["before", "after"])

            # The cancelled call's reply arrives first on the FIFO transport.
            comm.handle_recv("version-1")
            await asyncio.sleep(0)
            self.assertFalse(second.done())

            comm.handle_recv("version-2")
            self.assertEqual(await asyncio.wait_for(second, timeout=1.0), ["version-2"])

        asyncio.run(scenario())

    def test_partially_answered_cancelled_call_discards_only_owed_replies(self):
        async def scenario():
            comm = FanOutCommunicator(send=lambda obj: None, fan_out=4, mode="queueing")

            first = asyncio.create_task(comm("before"))
            await asyncio.sleep(0)
            comm.handle_recv("stale-0")
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            second = asyncio.create_task(comm("after"))
            await asyncio.sleep(0)
            # Exactly the three replies the cancelled call was still owed.
            for i in range(1, 4):
                comm.handle_recv(f"stale-{i}")
            await asyncio.sleep(0)
            self.assertFalse(second.done())

            for i in range(4):
                comm.handle_recv(f"fresh-{i}")
            self.assertEqual(
                await asyncio.wait_for(second, timeout=1.0),
                [f"fresh-{i}" for i in range(4)],
            )

        asyncio.run(scenario())

    def test_stale_reply_arriving_without_waiter_settles_the_debt(self):
        """If the stale reply lands before the next call starts, the next
        call's own reply must not be discarded in its place."""

        async def scenario():
            comm = FanOutCommunicator(send=lambda obj: None, fan_out=1, mode="queueing")

            first = asyncio.create_task(comm("before"))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            comm.handle_recv("version-1")  # no active waiter

            second = asyncio.create_task(comm("after"))
            await asyncio.sleep(0)
            comm.handle_recv("version-2")
            self.assertEqual(await asyncio.wait_for(second, timeout=1.0), ["version-2"])

        asyncio.run(scenario())

    def test_cancelled_queued_caller_owes_no_replies(self):
        """A caller cancelled while still queued never dispatched its
        request, so no reply is owed and none may be discarded."""

        async def scenario():
            sent = []
            comm = FanOutCommunicator(send=sent.append, fan_out=1, mode="queueing")

            first = asyncio.create_task(comm("A"))
            await asyncio.sleep(0)
            queued = asyncio.create_task(comm("B"))
            await asyncio.sleep(0)
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued

            comm.handle_recv("resp-A")
            self.assertEqual(await asyncio.wait_for(first, timeout=1.0), ["resp-A"])
            self.assertEqual(sent, ["A"])

            third = asyncio.create_task(comm("C"))
            await asyncio.sleep(0)
            comm.handle_recv("resp-C")
            self.assertEqual(await asyncio.wait_for(third, timeout=1.0), ["resp-C"])

        asyncio.run(scenario())

    def test_consecutive_cancellations_accumulate_stale_replies(self):
        async def scenario():
            comm = FanOutCommunicator(send=lambda obj: None, fan_out=1, mode="queueing")

            for obj in ("one", "two"):
                call = asyncio.create_task(comm(obj))
                await asyncio.sleep(0)
                call.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await call

            third = asyncio.create_task(comm("three"))
            await asyncio.sleep(0)
            comm.handle_recv("stale-one")
            comm.handle_recv("stale-two")
            await asyncio.sleep(0)
            self.assertFalse(third.done())

            comm.handle_recv("fresh")
            self.assertEqual(await asyncio.wait_for(third, timeout=1.0), ["fresh"])

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
