"""Submit full replacement texts to a private, opt-in local SGLang engine."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping

import msgspec

from .forward import ForwardEdit
from .plugin import METHOD
from .transactions import LiveUpdateReply


class ForwardSession:
    """One writer and one pending undo per engine. No source files are written."""

    def __init__(self, engine):
        self.engine = engine

    async def _send(self, request):
        from sglang.srt.managers.io_struct import RpcReqInput

        manager = self.engine.tokenizer_manager
        manager.auto_create_handle_loop()
        # Engine.collective_rpc discards successful payloads. Use its communicator
        # directly to return the checked plan and the transaction ID to the driver.
        replies = await manager.rpc_communicator(
            RpcReqInput(
                method=METHOD,
                parameters={"edit": msgspec.json.encode(request).decode()},
            )
        )
        (reply,) = replies
        if not reply.success:
            raise RuntimeError(reply.message)
        return msgspec.json.decode(reply.message, type=LiveUpdateReply)

    def _run(self, request, deadline_s=10.0):
        # Retry only a preflight refusal. Never replay a mutation after an RPC error.
        deadline = time.monotonic() + deadline_s
        while True:
            reply = self.engine.loop.run_until_complete(self._send(request))
            if reply.error_code != "busy":
                return reply
            if time.monotonic() >= deadline:
                raise TimeoutError(reply.message)
            time.sleep(0.05)

    def finish_warmup(self) -> LiveUpdateReply:
        """Seal startup observations before timing the original workload."""
        return self._run(ForwardEdit(operation="seal"))

    def check(
        self,
        files: Mapping[str, str | None],
        *,
        deadline_s: float = 30.0,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        """Preview against rank observations, bounding the wait for an idle engine."""
        return self._run(
            ForwardEdit(
                operation="check", files=dict(files), capability_epoch=capability_epoch
            ),
            deadline_s,
        )

    def apply(
        self, files: dict[str, str], *, capability_epoch: str = ""
    ) -> LiveUpdateReply:
        """Apply one eligible batch and return its undo ID after recapture."""
        return self._run(
            ForwardEdit(
                operation="apply",
                files=files,
                tx_id=uuid.uuid4().hex,
                capability_epoch=capability_epoch,
            )
        )

    def undo(self, tx_id: str) -> LiveUpdateReply:
        """Restore the original bindings and recapture their decode graphs."""
        return self._run(ForwardEdit(operation="undo", tx_id=tx_id))
