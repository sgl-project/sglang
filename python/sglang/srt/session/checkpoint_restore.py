"""Stage an immutable boundary and bind it to a fresh colocated request."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import IntEnum
from time import monotonic, time
from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.kv.storage import ResumeUnits
from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    CheckpointAttempt,
    DurableSessionError,
    LeaseConflict,
    SessionClosed,
    SessionNotFound,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.session.dsv41_checkpoint_codec import (
        Dsv41StateRestore,
        StagedDsv41Checkpoint,
    )

logger = logging.getLogger(__name__)
_FENCED_ERRORS = (LeaseConflict, SessionClosed, SessionNotFound)


class RestoreStatus(IntEnum):
    FENCED = -1
    MISS = 0
    PENDING = 1
    READY = 2


@dataclass(frozen=True)
class _StagedRestore:
    attempt: CheckpointAttempt
    checkpoint: BoundaryCheckpoint
    state: StagedDsv41Checkpoint
    lease_deadline: float

    @property
    def boundary(self) -> int:
        return self.state.layout.span.checkpoint_boundary


@dataclass(frozen=True)
class _DeviceCopy:
    full: torch.Tensor
    window: torch.Tensor
    host_ids: torch.Tensor | None
    state: Dsv41StateRestore | None
    ready: torch.cuda.Event
    host_index_staging: torch.Tensor | None = None


@dataclass(frozen=True)
class _RestoreTask:
    future: Future[_StagedRestore | None]
    deadline: float
    host_indices: torch.Tensor | None = None
    copy: _DeviceCopy | None = None
    validation: Future[float | None] | None = None

    def can_release(self) -> bool:
        return (
            self.future.done()
            and (self.copy is None or self.copy.ready.query())
            and (self.validation is None or self.validation.done())
        )


class Dsv41CheckpointRestorer:
    MAX_INFLIGHT = 2
    TIMEOUT = 5.0

    def __init__(
        self, *, controller, storage, window, codec, client, artifacts, tp_group
    ):
        self.controller = controller
        self.backend = controller.storage_backend
        self.plan = controller._persistent_storage_pool_plan
        self.host_pool = controller.mem_pool_host.anchor_entry.host_pool
        self.storage = storage
        self.window = window
        self.codec = codec
        self.client = client
        self.artifacts = artifacts
        self.tp_group = tp_group
        self.copy_stream = torch.cuda.Stream(device=codec.pool.device)
        self._executor = ThreadPoolExecutor(
            max_workers=self.MAX_INFLIGHT, thread_name_prefix="session-restore"
        )
        self._tasks: dict[object, _RestoreTask] = {}
        self._cancelled_metadata: list[Future] = []
        self._retired: list[_RestoreTask] = []

    def _reduce(self, value: int, op) -> int:
        if self.tp_group is None:
            return value
        vote = torch.tensor(value, dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(vote, op=op, group=self.tp_group)
        return int(vote.item())

    def reap_cancelled(self) -> None:
        """Release staging and device pages after every rank acknowledges I/O."""
        self._cancelled_metadata = [
            job for job in self._cancelled_metadata if not job.done()
        ]
        # Admission can stop before polling a request (e.g. when all KV pages
        # are tied up). An expired copy must give up its reservation anyway.
        now = monotonic()
        for handle, task in tuple(self._tasks.items()):
            if task.copy is not None and self._reduce(
                int(now >= task.deadline), torch.distributed.ReduceOp.MAX
            ):
                self._tasks.pop(handle)
                self._retire(task)
        still_reading = []
        for task in self._retired:
            if self._reduce(int(task.can_release()), torch.distributed.ReduceOp.MIN):
                self._release_task(task)
            else:
                still_reading.append(task)
        self._retired = still_reading

    def busy(self) -> bool:
        return bool(
            self._tasks
            or self._retired
            or any(not job.done() for job in self._cancelled_metadata)
        )

    def has_retired_staging(self) -> bool:
        return bool(self._retired)

    def reserved_tokens(self) -> tuple[int, dict[str, int]]:
        full = window = 0
        for task in (*self._tasks.values(), *self._retired):
            if task.copy is not None:
                full += task.copy.full.numel()
                window += task.copy.window.numel()
        return full, {self.window: window}

    def blocks_cache_reset(self) -> bool:
        return bool(self._reduce(int(self.busy()), torch.distributed.ReduceOp.MAX))

    def begin(self, req: Req) -> bool:
        attempt = getattr(req, "durable_checkpoint_attempt", None)
        if (
            attempt is None
            or attempt.parent_commit_id is None
            or req.finished()
            or req.kv.holds_kv
            or req.output_ids
            or req.cache_salt != attempt.key.tenant_id
            or req.extra_key is not None
            or self.controller.storage_backend is not self.backend
        ):
            return False
        # Keep the intent on all ranks, including a rank with no local capacity.
        # Its MISS vote makes the others abandon the same optimization.
        req.durable_restore_pending = True
        if (
            len(self._tasks) + len(self._retired) + len(self._cancelled_metadata)
            < self.MAX_INFLIGHT
        ):
            handle = req.cache_request_handle
            deadline = monotonic() + self.TIMEOUT
            self._tasks[handle] = _RestoreTask(
                self._executor.submit(
                    self._read_state,
                    attempt,
                    tuple(req.origin_input_ids),
                    req._compute_max_prefix_len(len(req.origin_input_ids)),
                    deadline,
                ),
                deadline,
            )
        return True

    def _read_state(
        self, attempt, input_ids, max_prefix, deadline
    ) -> _StagedRestore | None:
        try:
            return asyncio.run(
                self._find_checkpoint(attempt, input_ids, max_prefix, deadline)
            )
        except _FENCED_ERRORS:
            raise
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint read failed")
            return None

    async def _find_checkpoint(self, attempt, input_ids, max_prefix, deadline):
        before = None
        while monotonic() < deadline:
            source, before = await self.client.call(
                "lookup_restore_checkpoint",
                attempt,
                self.codec.fingerprint,
                max_prefix,
                before_commit_id=before,
            )
            if source is not None:
                prefix_domain = self.backend.persistent_page_domain()
                if prefix_domain is None:
                    return None
                tokens = source.tokens
                if input_ids[: len(tokens)] != tokens:
                    return None
                for item in sorted(
                    source.checkpoints,
                    key=lambda item: (-item.checkpoint_boundary, item.checkpoint_id),
                ):
                    if monotonic() >= deadline:
                        return None
                    if item.prefix_domain != prefix_domain:
                        continue
                    state = self.codec.stage_state(
                        item, source.commit, tokens, self.artifacts
                    )
                    if state is not None:
                        return _StagedRestore(
                            attempt, item, state, source.lease_deadline
                        )
            if before is None:
                break
        return None

    def _read_components(self, candidate, indices):
        try:
            checkpoint = candidate.checkpoint
            transfers = self.plan.transfers()
            keys = [page.logical_key for page in checkpoint.prefix_pages]
            for transfer in transfers:
                transfer.host_indices = indices
                transfer.keys = keys
            if not self.codec.stage_prefix(checkpoint, self.backend, transfers):
                return None
            lease_deadline = asyncio.run(
                self.client.call("validate_restore_attempt", candidate.attempt)
            )
            return replace(candidate, lease_deadline=lease_deadline)
        except _FENCED_ERRORS:
            raise
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint page read failed")
            return None

    def poll(self, req: Req, tree_cache) -> RestoreStatus:
        task = self._tasks.get(req.cache_request_handle)
        local = RestoreStatus.MISS
        ready = None
        if task is not None:
            within_budget = monotonic() < task.deadline
            if not task.future.done():
                if within_budget:
                    local = RestoreStatus.PENDING
            else:
                try:
                    ready = task.future.result()
                except _FENCED_ERRORS:
                    local = RestoreStatus.FENCED
                else:
                    if (
                        within_budget
                        and ready is not None
                        and ready.attempt == req.durable_checkpoint_attempt
                        and time() < ready.lease_deadline
                    ):
                        local = self._copy_status(task)
        status = RestoreStatus(self._reduce(int(local), torch.distributed.ReduceOp.MIN))
        if status is RestoreStatus.PENDING:
            return RestoreStatus.PENDING
        if status is RestoreStatus.READY:
            assert ready is not None
            if task.host_indices is not None:
                if task.copy is not None and task.validation is None:
                    self._tasks[req.cache_request_handle] = replace(
                        task,
                        validation=self._executor.submit(
                            self._validate_after_copy, ready.attempt
                        ),
                    )
                    return RestoreStatus.PENDING
                return RestoreStatus.READY
            if self._agree_source(ready) and self._begin_prefix_read(
                req, task, ready, tree_cache
            ):
                return RestoreStatus.PENDING
        self.cancel(req)
        return status if status is RestoreStatus.FENCED else RestoreStatus.MISS

    @staticmethod
    def _copy_status(task: _RestoreTask) -> RestoreStatus:
        if task.copy is None:
            return RestoreStatus.READY
        if not task.copy.ready.query():
            return RestoreStatus.PENDING
        if task.copy.state is None:
            return RestoreStatus.MISS
        validation = task.validation
        if validation is None:
            return RestoreStatus.READY
        if not validation.done():
            return RestoreStatus.PENDING
        deadline = validation.result()
        if deadline is None:
            return RestoreStatus.FENCED
        return RestoreStatus.READY if time() < deadline else RestoreStatus.MISS

    def _validate_after_copy(self, attempt: CheckpointAttempt) -> float | None:
        try:
            return asyncio.run(self.client.call("validate_restore_attempt", attempt))
        except _FENCED_ERRORS:
            return None
        except (DurableSessionError, ValueError, TypeError):
            logger.warning("Durable checkpoint writer could not be revalidated")
            return 0.0

    def _agree_source(self, ready: _StagedRestore) -> bool:
        if self.tp_group is None:
            return True
        checkpoint = ready.checkpoint
        # Independent lookups can select different complete ledger groups
        # at the same turn and boundary. Every rank must pick one group.
        source = (
            checkpoint.commit_id,
            ready.boundary,
            checkpoint.prefix_domain,
            checkpoint.tp_size,
            checkpoint.state_start,
        )
        ranks = [None] * torch.distributed.get_world_size(group=self.tp_group)
        torch.distributed.all_gather_object(ranks, source, group=self.tp_group)
        return all(other == source for other in ranks)

    def _begin_prefix_read(self, req, task, candidate, tree_cache) -> bool:
        boundary = candidate.boundary
        shortfall = self._reduce(
            max(0, boundary - self.host_pool.available_size()),
            torch.distributed.ReduceOp.MAX,
        )
        indices = None
        try:
            if shortfall:
                tree_cache.evict_host(shortfall)
            indices = self.host_pool.alloc(boundary)
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint host reservation failed")
        if not self._reduce(int(indices is not None), torch.distributed.ReduceOp.MIN):
            if indices is not None:
                self.host_pool.free(indices)
            return False
        self._tasks[req.cache_request_handle] = _RestoreTask(
            self._executor.submit(self._read_components, candidate, indices),
            task.deadline,
            indices,
        )
        return True

    def cancel(self, req: Req) -> None:
        if not getattr(req, "durable_restore_pending", False):
            return
        req.durable_restore_pending = False
        task = self._tasks.pop(req.cache_request_handle, None)
        if task is not None:
            self._retire(task)

    def _retire(self, task: _RestoreTask) -> None:
        task.future.cancel()
        if task.validation is not None:
            task.validation.cancel()
        if task.host_indices is not None:
            self._retired.append(task)
        elif not task.future.done():
            self._cancelled_metadata.append(task.future)

    def _release_task(self, task: _RestoreTask, *, installed: bool = False) -> None:
        if task.host_indices is not None:
            self.host_pool.free(task.host_indices)
        if task.copy is not None and not installed:
            self.storage.release_taken(self.window, task.copy.window)
            self.storage.release_taken(self.storage.owner, task.copy.full)

    def install(self, req: Req, tree_cache) -> RestoreStatus:
        """Start an agreed copy or install the completed, revalidated result."""
        handle = req.cache_request_handle
        task = self._tasks[handle]
        ready = task.future.result()
        if task.copy is None:
            copy = self._start_copy(req, ready, task.host_indices, tree_cache)
            if copy is None:
                self.cancel(req)
                return RestoreStatus.MISS
            self._tasks[handle] = replace(task, copy=copy)
            return RestoreStatus.PENDING

        self._tasks.pop(handle)
        req.durable_restore_pending = False
        full, window = task.copy.full, task.copy.window
        boundary, start = ready.boundary, ready.state.layout.swa_start
        rows = None
        window_owner_ids = None
        installed = False
        try:
            prepared = False
            try:
                if req.prefix_len < boundary and time() < task.validation.result():
                    rows = self.storage.take_rows(1)
                    if rows is not None:
                        self.storage.requests.write(
                            (rows[0], slice(0, boundary)), full.to(torch.int32)
                        )
                        root = tree_cache.root_node_handle(req.extra_key)
                        window_owner_ids = full[start:]
                        self.storage.bind_window(self.window, window_owner_ids, window)
                        prepared = True
            except Exception:
                logger.exception("Optional DSV4.1 checkpoint installation preparation failed")
            # The row and the window binding use reserved IDs. Publish them
            # to the request after all ranks finish preparing their copies.
            if not self._reduce(int(prepared), torch.distributed.ReduceOp.MIN):
                return RestoreStatus.MISS

            req.kv.req_pool_idx = rows[0]
            req.kv.clear_tree_prefix()
            req.kv.set_row_len(boundary)
            req.kv.set_evicted_seqlen(self.window, start)
            req.prefix_len = boundary
            req.last_node = root
            req.last_host_node = req.best_match_node = root
            req.host_hit_length = req.host_loaded_length = 0
            req.num_matched_prefix_tokens = boundary
            req.storage_hit_length = boundary
            req.storage_hit_start = 0
            req.matched_window_host_hit_lengths = {}
            req.swa_branching_seqlen = None
            installed = True
            logger.debug(
                "Installed durable checkpoint %s at token %d",
                ready.checkpoint.checkpoint_id,
                boundary,
            )
            return RestoreStatus.READY
        finally:
            if not installed:
                if window_owner_ids is not None:
                    self.storage.unbind_window(self.window, window_owner_ids)
                if rows is not None:
                    self.storage.release_rows(rows)
            self._release_task(task, installed=installed)

    def _start_copy(
        self, req: Req, ready, host_indices, tree_cache
    ) -> _DeviceCopy | None:
        boundary = ready.boundary
        tail = boundary - ready.state.layout.swa_start
        blocked = req.prefix_len >= boundary or time() >= ready.lease_deadline
        full_short = window_short = 0
        if not blocked:
            try:
                full_short = max(
                    0, boundary - self.storage.available_units(self.storage.owner)
                )
                window_short = max(0, tail - self.storage.available_units(self.window))
            except Exception:
                logger.exception("Optional DSV4.1 checkpoint capacity check failed")
                blocked = True
        if self.tp_group is not None:
            vote = torch.tensor(
                [blocked, full_short, window_short], dtype=torch.int64, device="cpu"
            )
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MAX, group=self.tp_group
            )
            blocked, full_short, window_short = vote.tolist()
        if blocked:
            return None

        full = window = None
        try:
            if full_short or window_short:
                # Use the same eviction targets so all ranks evict the same
                # tree entries even when free capacity differs.
                tree_cache.evict_until(
                    EvictParams(
                        num_tokens=full_short,
                        window_num_tokens={self.window: window_short},
                    )
                )
            if time() < ready.lease_deadline:
                full = self.storage.take_units(self.storage.owner, boundary)
                if full is not None:
                    window = self.storage.take_units(self.window, tail)
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint page allocation failed")
        if self._reduce(int(window is not None), torch.distributed.ReduceOp.MIN):
            return self._submit_copy(ready, host_indices, full, window)

        if window is not None:
            self.storage.release_taken(self.window, window)
        if full is not None:
            self.storage.release_taken(self.storage.owner, full)
        return None

    def _submit_copy(self, ready, host_indices, full, window) -> _DeviceCopy:
        device, page_size = self.codec.pool.device, self.codec.pool.page_size
        layout = ready.state.layout
        completion = torch.cuda.Event()
        ticket = host = host_index_staging = None
        try:
            window_units = (window[::page_size] // page_size).cpu()
            host_index_staging = host_indices.pin_memory()
            self.copy_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(self.copy_stream):
                try:
                    host = host_index_staging.to(device, non_blocking=True)
                    for spec in self.plan.specs:
                        entry = self.controller.mem_pool_host.entry_map[spec.name]
                        for layer in range(entry.host_pool.layer_num):
                            entry.host_pool.load_to_device_per_layer(
                                entry.device_pool,
                                host,
                                full,
                                layer,
                                self.controller.io_backend,
                            )
                    ticket = self.codec.restore(
                        layout,
                        ResumeUnits(
                            unit_ids=window_units,
                            token_start=layout.swa_start,
                            token_boundary=ready.boundary,
                        ),
                        dict(ready.state.state),
                    )
                except Exception:
                    logger.exception("Optional DSV4.1 checkpoint H2D failed")
        except Exception:
            logger.exception("Optional DSV4.1 checkpoint H2D preparation failed")
        # Cover partial launches as well as successful imports. Keep the
        # staging and destinations owned by the task until this event lands.
        completion.record(self.copy_stream)
        return _DeviceCopy(full, window, host, ticket, completion, host_index_staging)

    def reject_install(self, req: Req, tree_cache) -> None:
        tree_cache.free_kv_row(req.kv, [(0, req.prefix_len)])
        self.storage.release_row(req)
        req.kv.truncate(0)
        req.kv.mark_kv_released()
        req.prefix_len = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        for task in (*self._retired, *self._tasks.values()):
            if task.copy is not None:
                task.copy.ready.synchronize()
            self._release_task(task)
        self._tasks.clear()
        self._retired.clear()
        self._cancelled_metadata.clear()
