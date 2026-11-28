"""Capture terminal DSV4.1 state and publish it independently of turn commit."""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from time import monotonic
from typing import TYPE_CHECKING

import torch

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_serving
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts
from sglang.srt.session.checkpoint_codec import CheckpointSpan
from sglang.srt.session.durable_service import DurableStoreClient
from sglang.srt.session.durable_types import (
    BranchCommit,
    CheckpointAttempt,
    CheckpointQuotaExceeded,
    LeaseConflict,
    SessionClosed,
    SessionNotFound,
)
from sglang.srt.session.retention_gc import CHECKPOINT_PUBLISH_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.session.dsv41_checkpoint_codec import (
        Dsv41CheckpointCodec,
        FrozenDsv41State,
    )

logger = logging.getLogger(__name__)


async def lookup_committed_attempt(
    client: DurableStoreClient, attempt: CheckpointAttempt
) -> tuple[BranchCommit | None, bool]:
    """Return (commit, can_retry), without accepting a later attempt's receipt."""
    key, branch = attempt.key, attempt.branch_id
    # Read the head first so an acknowledgement racing lease release can
    # still be observed in the turn read below.
    head = await client.call("get_head", key, branch)
    admitted = await client.call("get_turn", key, branch, attempt.idempotency_key)
    if (
        admitted.attempt_id != attempt.attempt_id
        or admitted.writer_epoch != attempt.writer_epoch
    ):
        return None, False
    if admitted.receipt is None:
        return (
            None,
            head.writer_epoch == attempt.writer_epoch and head.lease_owner is not None,
        )
    commit = await client.call("get_commit", key, admitted.receipt.commit_id)
    if (
        commit.attempt_id != attempt.attempt_id
        or commit.writer_epoch != attempt.writer_epoch
        or commit.parent_commit_id != attempt.parent_commit_id
    ):
        return None, False
    return commit, False


class Dsv41CheckpointPublisher:
    MAX_PENDING = 2
    PUBLISH_TIMEOUT = CHECKPOINT_PUBLISH_TIMEOUT_SECONDS
    POLL_INTERVAL = 0.1

    def __init__(
        self,
        *,
        controller,
        storage,
        window,
        codec: Dsv41CheckpointCodec,
        client: DurableStoreClient,
        artifacts: FileBoundaryArtifacts,
    ):
        self.controller = controller
        self.backend = controller.storage_backend
        self.storage = storage
        self.window = window
        self.codec = codec
        self._copy_stream = torch.cuda.Stream(device=codec.pool.device)
        self.client = client
        self.artifacts = artifacts
        self._stop = threading.Event()
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="session-checkpoint"
        )
        self._jobs: set[Future] = set()

    @classmethod
    def for_cache(cls, tree_cache, *, overlap: bool, speculative: bool):
        serving = get_serving()
        if (
            not serving.durable_session_store_socket
            or not serving.durable_session_checkpoint_dir
            or overlap
            or speculative
        ):
            return None
        controller = getattr(tree_cache, "cache_controller", None)
        if (
            controller is None
            or not controller.enable_storage
            or not getattr(controller, "_persistent_storage_pool_plan", None)
            or controller.write_policy != "write_through"
            or not (controller.storage_config.extra_config or {}).get(
                "dsv4_cache_namespace_digest"
            )
        ):
            return None
        from sglang.srt.session.dsv41_checkpoint_codec import Dsv41CheckpointCodec

        allocator = tree_cache.token_to_kv_pool_allocator
        window = window_sub_pool_of(allocator)
        storage = kv_storage_of(tree_cache.req_to_token_pool, allocator)
        codec = Dsv41CheckpointCodec.for_pool(
            allocator.get_kvcache(),
            retained_window=storage.retained_window_lengths().get(window, 0),
            speculative=speculative,
        )
        if codec is None:
            return None
        return cls(
            controller=controller,
            storage=storage,
            window=window,
            codec=codec,
            client=DurableStoreClient(
                serving.durable_session_store_socket, timeout=2.0
            ),
            artifacts=FileBoundaryArtifacts(serving.durable_session_checkpoint_dir),
        )

    def busy(self) -> bool:
        self._jobs = {job for job in self._jobs if not job.done()}
        return bool(self._jobs)

    def blocks_storage_detach(self, tp_cpu_group) -> bool:
        busy = self.busy()
        if tp_cpu_group is None:
            return busy
        vote = torch.tensor(int(busy), dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MAX, group=tp_cpu_group
        )
        return bool(vote.item())

    def capture(self, req: Req, materialized_len: int) -> None:
        """Gather while the request owns its source pages. D2H drains separately."""
        attempt = getattr(req, "durable_checkpoint_attempt", None)
        if (
            attempt is None
            or not req.kv.holds_kv
            or req.skip_radix_cache_insert
            or isinstance(req.finished_reason, FINISH_ABORT)
            or req.cache_salt != attempt.key.tenant_id
            or req.extra_key is not None
            or self._stop.is_set()
            or self.controller.storage_backend is not self.backend
            or self.controller.write_policy != "write_through"
            or materialized_len <= 0
            or materialized_len % self.codec.pool.page_size
            or req.owned_kv_len() != materialized_len
        ):
            return
        self.busy()
        if len(self._jobs) >= self.MAX_PENDING:
            return
        accepted = req.output_ids_through_stop
        prompt_len = len(req.origin_input_ids)
        logical_len = prompt_len + len(accepted)
        if materialized_len < prompt_len or materialized_len not in (
            logical_len,
            logical_len - 1,
        ):
            return

        snapshot = None
        try:
            span = CheckpointSpan(logical_len, materialized_len, materialized_len)
            tail = self.storage.resume_units(
                self.window, req, token_start=0, token_boundary=materialized_len
            )
            tokens = tuple(req.origin_input_ids) + tuple(
                accepted[: materialized_len - prompt_len]
            )
            # The supported non-overlap loop launches the terminal forward
            # and processes its result on the current scheduler stream.
            completed = torch.cuda.current_stream(self.codec.pool.device).record_event()
            with torch.cuda.stream(self._copy_stream):
                snapshot = self.codec.freeze(
                    span,
                    tail,
                    completed=completed,
                    tenant_id=attempt.key.tenant_id,
                    model_identity=attempt.model_identity,
                    materialized_tokens=tokens,
                )
            if snapshot is not None:
                # Only the independent GPU gather is on the retirement path.
                # Once it finishes, all physical request slots can be reused.
                snapshot.source_read.synchronize()
                self._jobs.add(self._worker.submit(self._publish, snapshot, attempt))
        except Exception:
            logger.exception("Optional DSV4.1 terminal checkpoint capture failed")
            if snapshot is not None:
                # Without an owning job, retain the staging until the transfer
                # finishes before allowing request retirement to proceed.
                snapshot.ready.synchronize()

    def _publish(self, snapshot: FrozenDsv41State, attempt: CheckpointAttempt) -> None:
        try:
            # Even during shutdown the private staging cannot be released
            # before the D2H acknowledgement.
            snapshot.ready.synchronize()
            if self._stop.is_set():
                return
            if not snapshot.has_complete_state():
                logger.debug(
                    "Skipping invalid DSV4.1 SWA snapshot for session %s, attempt %s",
                    attempt.key.session_id,
                    attempt.attempt_id,
                )
                return
            asyncio.run(self._publish_committed(snapshot, attempt))
        except (SessionClosed, SessionNotFound, LeaseConflict, CheckpointQuotaExceeded):
            return
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint publication failed")

    async def _publish_committed(
        self, snapshot: FrozenDsv41State, attempt: CheckpointAttempt
    ) -> None:
        deadline = monotonic() + self.PUBLISH_TIMEOUT
        commit = None
        while not self._stop.is_set() and monotonic() < deadline:
            if commit is None:
                commit, pending = await lookup_committed_attempt(self.client, attempt)
                if commit is None:
                    if not pending:
                        return
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue
                if (
                    commit.logical_committed_len
                    != snapshot.layout.span.logical_committed_len
                ):
                    return
                tokens = await self.client.call(
                    "read_history",
                    commit.key,
                    commit.branch_id,
                    commit_id=commit.commit_id,
                )
            prepared = snapshot.prepare_artifacts(
                commit, tokens, self.backend, self.artifacts
            )
            if prepared is not None:
                descriptor, payloads = prepared
                with self.artifacts.publication():
                    if self._stop.is_set():
                        return
                    capacity = await self.client.call(
                        "check_checkpoint_quota", commit.key, descriptor
                    )
                    if capacity is not None:
                        self.artifacts.check_upload_budget(
                            descriptor.component_refs, capacity
                        )
                    for ref in descriptor.component_refs:
                        if self._stop.is_set():
                            return
                        self.artifacts.write(
                            descriptor.prefix_identity,
                            descriptor.compatibility_fingerprint,
                            ref,
                            payloads[ref.component],
                        )
                    if self._stop.is_set():
                        return
                    await self.client.call(
                        "publish_checkpoint",
                        commit.key,
                        descriptor,
                        attempt_id=attempt.attempt_id,
                    )
                return
            # The ordinary write-through backup may still be moving the
            # terminal page. State files are written only after all refs exist.
            await asyncio.sleep(self.POLL_INTERVAL)
        if not self._stop.is_set():
            logger.debug(
                "Timed out waiting for DSV4.1 checkpoint inputs for session %s, attempt %s",
                attempt.key.session_id,
                attempt.attempt_id,
            )

    def close(self) -> None:
        self._stop.set()
        self._worker.shutdown(wait=True)
        self._jobs.clear()
