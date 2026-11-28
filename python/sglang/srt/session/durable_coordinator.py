"""Turn-boundary replay and acknowledgement, independent of GPU ownership."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, suppress
from dataclasses import asdict, dataclass

from sglang.srt.session.durable_service import DurableStoreClient
from sglang.srt.session.durable_types import (
    BranchCommit,
    CheckpointAttempt,
    IdempotencyConflict,
    LeaseConflict,
    SessionClosed,
    SessionKey,
    SessionNotFound,
    StoreUnavailable,
    TurnRequest,
    TurnResult,
    VersionConflict,
    WriterLease,
    canonical_json,
)

logger = logging.getLogger(__name__)


def check_durable_weight_update_allowed():
    from sglang.srt.runtime_context import get_serving

    if get_serving().durable_session_store_socket:
        raise ValueError(
            "Durable replay requires immutable weights; restart with a new model identity to change weights"
        )


@dataclass(frozen=True)
class DurableTurnContext:
    key: SessionKey
    branch_id: str
    expected_head_version: int


def _receipt_meta(receipt):
    return {**asdict(receipt), "durable": True, "checkpoint_status": "unavailable"}


def _saved_response(commit: BranchCommit):
    meta = json.loads(commit.result.metadata_json)
    meta["durable_session"] = _receipt_meta(commit.receipt)
    return {
        "text": commit.result.output_text,
        "output_ids": list(commit.result.output_ids),
        "meta_info": meta,
    }


class DurableSessionCoordinator:
    def __init__(self, client: DurableStoreClient, *, lease_seconds: float = 120):
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("Durable writer lease duration must be positive")
        self.client = client
        self.lease_seconds = lease_seconds

    async def _acquire_writer(self, context: DurableTurnContext) -> WriterLease:
        owner = uuid.uuid4().hex
        acquisition = asyncio.create_task(
            self.client.call(
                "acquire_writer",
                context.key,
                context.branch_id,
                owner,
                expected_head_version=context.expected_head_version,
                lease_seconds=self.lease_seconds,
            )
        )
        try:
            return await asyncio.shield(acquisition)
        except (asyncio.CancelledError, StoreUnavailable):
            # The ledger may have committed the lease before the client lost
            # the receipt. Drain the RPC before deciding what to release.
            await asyncio.shield(
                self._discard_unclaimed_writer(context, owner, acquisition)
            )
            raise

    async def _discard_unclaimed_writer(
        self,
        context: DurableTurnContext,
        owner: str,
        acquisition: asyncio.Task[WriterLease],
    ) -> None:
        try:
            try:
                lease = await acquisition
            except StoreUnavailable:
                head = await self.client.call(
                    "get_head", context.key, context.branch_id
                )
                if head.lease_owner != owner or head.lease_deadline is None:
                    return
                lease = WriterLease(
                    context.key,
                    context.branch_id,
                    owner,
                    head.writer_epoch,
                    head.lease_deadline,
                )
            await self.client.call("release_writer", lease)
        except (LeaseConflict, SessionClosed, SessionNotFound, VersionConflict):
            pass  # The acquisition failed or the owner has already been fenced.
        except Exception:
            logger.warning(
                "Durable writer acquisition cleanup was not confirmed; the lease will expire",
                exc_info=True,
            )

    async def generate(
        self,
        context: DurableTurnContext,
        request: TurnRequest,
        infer: Callable[[tuple[int, ...], CheckpointAttempt], AsyncIterator[dict]],
        *,
        incremental: bool = False,
    ) -> AsyncIterator[dict]:
        """Infer from durable history; only the final receipt confirms success.

        infer creates a fresh normal request. Its output_ids must be the
        scheduler's accepted prefix through stop, never speculative candidates.
        Closing it must perform the normal abort/resource cleanup.
        """
        key, branch = context.key, context.branch_id
        try:
            previous = await self.client.call(
                "get_turn", key, branch, request.idempotency_key
            )
        except SessionNotFound:
            previous = None
        if previous is not None:
            if (
                previous.request != request
                or previous.expected_head_version != context.expected_head_version
            ):
                raise IdempotencyConflict(
                    "Turn key already names different input facts"
                )
            if previous.receipt is not None:
                commit = await self.client.call(
                    "get_commit", key, previous.receipt.commit_id
                )
                yield _saved_response(commit)
                return

        lease = await self._acquire_writer(context)

        async def renew():
            nonlocal lease
            while True:
                await asyncio.sleep(self.lease_seconds / 3)
                lease = await self.client.call(
                    "renew_writer", lease, lease_seconds=self.lease_seconds
                )

        heartbeat = asyncio.create_task(renew())

        async def guarded(operation):
            task = asyncio.ensure_future(operation)
            try:
                await asyncio.wait(
                    (task, heartbeat), return_when=asyncio.FIRST_COMPLETED
                )
                if heartbeat.done():
                    raise StoreUnavailable(
                        "Durable writer renewal failed; this attempt was stopped"
                    ) from heartbeat.exception()
                return await task
            finally:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task

        final = None
        try:
            admission = await guarded(
                self.client.call(
                    "begin_turn",
                    lease,
                    request,
                    expected_head_version=context.expected_head_version,
                    attempt_id=uuid.uuid4().hex,
                )
            )
            if admission.receipt is not None:
                commit = await self.client.call(
                    "get_commit", key, admission.receipt.commit_id
                )
                final = _saved_response(commit)
            else:
                full_input = await guarded(
                    self.client.call(
                        "read_turn_input", key, branch, request.idempotency_key
                    )
                )
                output_ids, text_parts = [], []
                async with aclosing(
                    infer(full_input, CheckpointAttempt.from_admission(admission))
                ) as outputs:
                    while True:
                        try:
                            output = await guarded(anext(outputs))
                        except StopAsyncIteration:
                            break
                        if "output_ids" not in output:
                            raise ValueError(
                                "Durable inference requires accepted output token IDs"
                            )
                        meta = output["meta_info"]
                        reason = meta.get("finish_reason")
                        if incremental:
                            output_ids.extend(output.get("output_ids", ()))
                            text_parts.append(output.get("text") or "")
                        else:
                            output_ids = list(output.get("output_ids", ()))
                            text_parts = [output.get("text") or ""]
                        if reason is None:
                            provisional = {
                                **output,
                                "meta_info": {
                                    **meta,
                                    "durable_session": {
                                        "durable": False,
                                        "checkpoint_status": "unavailable",
                                    },
                                },
                            }
                            yield provisional
                            continue
                        if reason.get("type") not in ("stop", "length"):
                            raise ValueError(
                                "An aborted or incomplete turn cannot be durably committed"
                            )
                        saved_meta = {
                            name: value
                            for name, value in meta.items()
                            if name
                            in (
                                "finish_reason",
                                "prompt_tokens",
                                "completion_tokens",
                                "reasoning_tokens",
                                "cached_tokens",
                            )
                        }
                        usage = {
                            name: value
                            for name, value in saved_meta.items()
                            if name != "finish_reason"
                        }
                        result = TurnResult(
                            tuple(output_ids),
                            "".join(text_parts),
                            reason["type"],
                            canonical_json(usage),
                            canonical_json(saved_meta),
                        )
                        receipt = await guarded(
                            self.client.call("commit_turn", lease, admission, result)
                        )
                        final = {
                            **output,
                            "meta_info": {
                                **meta,
                                "durable_session": _receipt_meta(receipt),
                            },
                        }
                        break
                if final is None:
                    raise ValueError("Inference ended without a completed turn")
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await heartbeat
            # Resolve outstanding RPCs in the service before releasing the epoch.
            # A commit might already have completed even if its reply was lost.
            try:
                await asyncio.shield(self.client.call("release_writer", lease))
            except (LeaseConflict, SessionClosed):
                pass  # Already fenced; a newer writer owns its own lease.
            except Exception:
                logger.warning(
                    "Durable writer release was not confirmed; the lease will expire",
                    exc_info=True,
                )
        # Release the writer before yielding: non-streaming HTTP consumers take
        # exactly one response and need not advance/close the generator again.
        yield final
