from __future__ import annotations

import asyncio
import copy
import logging
from typing import Callable, Generic, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class FanOutCommunicator(Generic[T]):
    """Fan-out request + collect response primitive over zmq.

    One send is fanned out to `fan_out` recipients; the caller awaits until
    all `fan_out` responses are collected. Supports two modes:
    - "queueing": requests are serialized; concurrent callers wait in a FIFO queue.
    - "watching": concurrent callers share a single in-flight request and all
      receive the same result when it completes.

    Only one request is in-flight at any time in either mode.

    ``correlation_attr`` optionally rejects late responses from an abandoned
    queueing call after its caller has timed out or been cancelled.
    """

    _STRAGGLER_WINDOW_S = 0.05
    _STRAGGLER_POLL_S = 0.005

    def __init__(
        self,
        send: Callable[[T], None],
        fan_out: int,
        mode: str = "queueing",
        correlation_attr: Optional[str] = None,
    ):
        self._send = send
        self._fan_out = fan_out
        self._mode = mode
        self._correlation_attr = correlation_attr
        self._result_event: Optional[asyncio.Event] = None
        self._result_values: Optional[List[T]] = None
        # DP rank of each reply, None when the sender did not stamp one.
        self._result_senders: Optional[List[Optional[int]]] = None
        self._result_fan_out: Optional[int] = None
        # Replies from DP ranks at or above this are from retired ranks.
        self._live_senders: Optional[int] = None
        self._result_correlation: Optional[object] = None
        self._queueing_lock = asyncio.Lock()

        assert mode in ["queueing", "watching"]
        assert correlation_attr is None or mode == "queueing"

    async def queueing_call(self, obj: T):
        # asyncio.Lock is FIFO-fair: a new caller cannot acquire while earlier
        # callers are still waiting, so requests are strictly serialized in
        # arrival order. It also releases on exception/cancellation, so a
        # failed caller never blocks the callers queued behind it.
        async with self._queueing_lock:
            event = asyncio.Event()
            self._result_event = event
            self._result_values = []
            self._result_senders = []
            self._result_fan_out = self._fan_out
            requested = self._fan_out
            self._result_correlation = (
                getattr(obj, self._correlation_attr)
                if obj is not None and self._correlation_attr is not None
                else None
            )
            try:
                if obj is not None:
                    self._send(obj)
                await event.wait()
                # Snapshot: a straggler absorbed below must not reach the caller.
                result_values = list(self._result_values)
                # Absorb replies a set_fan_out shrink left owed, so the next call never
                # sees them; one slower than the window still reaches handle_recv.
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self._STRAGGLER_WINDOW_S
                while len(self._result_values) < requested and loop.time() < deadline:
                    await asyncio.sleep(self._STRAGGLER_POLL_S)
                return result_values
            finally:
                if self._result_event is event:
                    self._result_event = self._result_values = None
                    self._result_senders = self._result_fan_out = None
                    self._result_correlation = None

    async def watching_call(self, obj):
        if self._result_event is None:
            assert self._result_values is None
            self._result_values = []
            self._result_senders = []
            self._result_event = asyncio.Event()
            self._result_fan_out = self._fan_out

            if obj is not None:
                self._send(obj)

        # Capture local refs before await -- after event fires, the first
        # awakened coroutine clears shared state; later awaiters use local refs.
        values = self._result_values
        event = self._result_event
        await event.wait()

        result_values = copy.deepcopy(values)
        if self._result_event is event:
            self._result_event = self._result_values = None
            self._result_senders = self._result_fan_out = None
        return result_values

    async def __call__(self, obj):
        if self._mode == "queueing":
            return await self.queueing_call(obj)
        else:
            return await self.watching_call(obj)

    def set_fan_out(self, fan_out: int, live_senders: Optional[int] = None):
        # Shrink mid-call: lower in-flight expected replies (retirees already exited).
        self._fan_out = fan_out
        self._live_senders = live_senders
        if self._result_fan_out is not None and fan_out < self._result_fan_out:
            self._result_fan_out = fan_out
            if live_senders is not None:
                # In place: a watching caller holds a reference to the list.
                kept = [
                    (value, sender)
                    for value, sender in zip(self._result_values, self._result_senders)
                    if sender is None or sender < live_senders
                ]
                self._result_values[:] = [value for value, _ in kept]
                self._result_senders[:] = [sender for _, sender in kept]
            if len(self._result_values) >= fan_out:
                self._result_event.set()

    def handle_recv(self, recv_obj: T, sender: Optional[int] = None):
        if (
            self._result_values is None
            or self._result_event is None
            or self._result_fan_out is None
        ):
            logger.debug(
                "Dropping communicator response without active waiter: %s",
                type(recv_obj).__name__,
            )
            return
        if (
            sender is not None
            and self._live_senders is not None
            and sender >= self._live_senders
        ):
            logger.debug("Dropping a reply from retired DP rank %d", sender)
            return
        if (
            self._correlation_attr is not None
            and getattr(recv_obj, self._correlation_attr, None)
            != self._result_correlation
        ):
            logger.debug(
                "Dropping communicator response with stale %s: %s",
                self._correlation_attr,
                getattr(recv_obj, self._correlation_attr, None),
            )
            return
        self._result_values.append(recv_obj)
        self._result_senders.append(sender)
        # >=, not ==: set_fan_out can lower the target below what already arrived.
        if len(self._result_values) >= self._result_fan_out:
            self._result_event.set()

    @staticmethod
    def merge_results(results):
        all_success = all([r.success for r in results])
        all_message = [r.message for r in results]
        all_message = " | ".join(all_message)
        return all_success, all_message
