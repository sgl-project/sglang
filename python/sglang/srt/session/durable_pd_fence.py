"""Check the durable writer at the end of a native P/D receive."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import time
from typing import TYPE_CHECKING

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.runtime_context import get_serving
from sglang.srt.session.durable_pd import prefill_room
from sglang.srt.session.durable_service import DurableStoreClient
from sglang.srt.session.durable_types import CheckpointAttempt, DurableSessionError

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest


@dataclass(frozen=True)
class DurableReceiveValidation:
    attempt: CheckpointAttempt
    room: int
    deadline: Future[float]


class DurableDecodeFence:
    def __init__(self, client: DurableStoreClient):
        self.client = client
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="session-pd"
        )

    @classmethod
    def for_worker(cls):
        serving = get_serving()
        if serving.durable_session_store_socket and serving.durable_session_prefill_url:
            return cls(
                DurableStoreClient(serving.durable_session_store_socket, timeout=2.0)
            )
        return None

    def _validate(self, attempt: CheckpointAttempt) -> float:
        return asyncio.run(self.client.call("validate_restore_attempt", attempt))

    def poll(self, decode_req: DecodeRequest) -> int:
        req = decode_req.req
        attempt = getattr(req, "durable_checkpoint_attempt", None)
        if attempt is None:
            return KVPoll.Success
        room = req.bootstrap_room
        if room != prefill_room(attempt):
            decode_req.durable_receive_failed = True
            return KVPoll.Failed
        validation = decode_req.durable_receive_validation
        if validation is None:
            decode_req.durable_receive_validation = DurableReceiveValidation(
                attempt, room, self._worker.submit(self._validate, attempt)
            )
            return KVPoll.Transferring
        if validation.attempt == attempt and validation.room == room:
            if not validation.deadline.done():
                return KVPoll.Transferring
            try:
                if time() < validation.deadline.result():
                    return KVPoll.Success
            except (DurableSessionError, ValueError, TypeError):
                pass
        decode_req.durable_receive_failed = True
        return KVPoll.Failed

    def close(self) -> None:
        self._worker.shutdown(wait=True, cancel_futures=True)


class DurableReceiveGatedKVReceiver:
    """Validate the writer after the receiver and any HiCache restore succeed."""

    def __init__(self, decode_req: DecodeRequest, receiver, fence: DurableDecodeFence):
        self.decode_req = decode_req
        self.receiver = receiver
        self.fence = fence

    def poll(self) -> int:
        poll = self.receiver.poll()
        if poll == KVPoll.Success:
            return self.fence.poll(self.decode_req)
        return poll
