"""Publishes the ids of deleted video jobs and abandoned image requests to the
replica drivers, see managers/request_cancel.py."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import zmq
from fastapi import Request

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class CancelDeliveryError(RuntimeError):
    """The caller must retain the job and retry cancellation."""


class CancelPublisher:
    """Enqueue cancellations for all replica drivers, or reject for retry."""

    def __init__(self, endpoint: str, replicas: int = 1):
        self._endpoint = endpoint
        self._replicas = replicas
        self._subscribers = 0
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.XPUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        # cancellation is a control command: backpressure must not silently drop it
        self._socket.setsockopt(zmq.XPUB_NODROP, 1)
        self._socket.setsockopt(zmq.XPUB_VERBOSER, 1)
        try:
            self._socket.bind(endpoint)
        except zmq.ZMQError:
            self._context.destroy(linger=0)
            raise

    def publish(self, request_id: str) -> None:
        try:
            while self._socket.poll(0, zmq.POLLIN):
                subscribed = self._socket.recv(zmq.NOBLOCK)
                self._subscribers += 1 if subscribed[0] else -1
            if self._subscribers < self._replicas:
                raise CancelDeliveryError("Not all replica drivers are connected")
            self._socket.send(request_id.encode(), flags=zmq.NOBLOCK)
        except zmq.ZMQError as e:
            raise CancelDeliveryError(
                "Cancellation channel is unavailable or full"
            ) from e

    def close(self) -> None:
        self._context.destroy(linger=0)
        with suppress(FileNotFoundError):
            os.unlink(self._endpoint.removeprefix("ipc://"))


_publisher: CancelPublisher | None = None


def start_cancel_publisher(endpoint: str, replicas: int = 1) -> None:
    global _publisher
    _publisher = CancelPublisher(endpoint, replicas)


def stop_cancel_publisher() -> None:
    global _publisher
    if _publisher is not None:
        _publisher.close()
        _publisher = None


def publish_cancel(request_id: str) -> None:
    if _publisher is not None:
        _publisher.publish(request_id)


@asynccontextmanager
async def cancel_on_disconnect(request: Request, batch: Req) -> AsyncIterator[None]:
    """Cancel ``batch`` if the client of ``request`` disconnects."""
    batch.cancellable = True
    # required to cancel a request that is merged into a dynamic batch
    batch.report_progress = True

    async def watch() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass
        try:
            publish_cancel(batch.request_id)
        except CancelDeliveryError as e:
            logger.warning("Could not cancel request %s: %s", batch.request_id, e)

    watcher = asyncio.create_task(watch())
    try:
        yield
    finally:
        watcher.cancel()
