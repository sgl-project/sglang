"""Protocol-neutral runtime for the EPD encoder server.

The current runtime keeps :class:`EncoderScheduler` and the rank-0
:class:`server.MMEncoder` in the same process.  It also owns HTTP's
existing DP replica processes and dispatch plumbing so another transport can
reuse that backend topology without importing the HTTP server.
"""

import asyncio
import atexit
import contextlib
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from typing import Dict, List, Optional, Set, Tuple

import zmq
import zmq.asyncio

import sglang.srt.disaggregation.encoder.server as server_module
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.encoder.server import (
    ENCODER_MAX_BATCH_SIZE,
    ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    MMEncoder,
    MMError,
    await_task_completion_on_cancel,
    launch_encoder,
)
from sglang.srt.entrypoints.server_utils import set_prometheus_multiproc_dir
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.managers.io_struct import (
    ProfileReq,
    ProfileReqType,
    async_sock_recv,
    async_sock_send,
    sock_send,
    wrap_as_pickle,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import EncoderMetricsCollector
from sglang.srt.observability.req_time_stats import EncoderReqTimeStats
from sglang.srt.observability.trace import (
    process_tracing_init,
    trace_set_thread_info,
)
from sglang.srt.runtime_context import (
    get_device,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import configure_logger, random_uuid
from sglang.srt.utils.device import maybe_reindex_device_id
from sglang.srt.utils.network import NetworkAddress, get_free_port, get_zmq_socket

logger = logging.getLogger(__name__)


class _PrefetchBudgetContention(Exception):
    """Internal signal raised when an in-progress prefetch exceeds the byte budget."""

    def __init__(self, needed_bytes: int):
        super().__init__()
        self.needed_bytes = int(needed_bytes)


class _PrefetchByteBudget:
    """Limit staged HTTP bytes. A single oversize request may proceed alone."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self._changed = asyncio.Event()
        self._reserve_waiters: OrderedDict[asyncio.Future, int] = OrderedDict()

    def has_room(self) -> bool:
        return self.max_bytes <= 0 or (
            not self._reserve_waiters and self.used_bytes < self.max_bytes
        )

    async def wait_for_room(self) -> None:
        while not self.has_room():
            self._changed.clear()
            await self._changed.wait()

    def _wake_waiters(self) -> None:
        while self._reserve_waiters:
            fut, size = next(iter(self._reserve_waiters.items()))
            if (
                not fut.cancelled()
                and self.used_bytes
                and self.used_bytes + size > self.max_bytes
            ):
                break
            self._reserve_waiters.pop(fut)
            if not fut.cancelled():
                self.used_bytes += size
                fut.set_result(None)
        if self.has_room():
            self._changed.set()

    async def reserve(self, size: int) -> None:
        # FIFO reservations let a partially downloaded request retry without
        # holding its earlier images while waiting for the remaining bytes.
        fut = asyncio.get_running_loop().create_future()
        self._reserve_waiters[fut] = size
        self._wake_waiters()
        try:
            await fut
        except asyncio.CancelledError:
            self._reserve_waiters.pop(fut, None)
            if not fut.cancelled():  # Granted just before cancellation.
                self.used_bytes -= size
            self._wake_waiters()
            raise

    def release(self, size: int) -> None:
        if size:
            self.used_bytes -= size
            self._wake_waiters()


class _PrefetchAttempt:
    def __init__(self, budget: _PrefetchByteBudget, reserved: int):
        self.budget = budget
        self.held = reserved
        self.loaded = 0

    def charge_image(self, size: int) -> None:
        if self.budget.max_bytes <= 0:
            return
        needed = self.loaded + size
        extra = max(0, needed - self.held)
        if (
            extra
            and self.budget.used_bytes > self.held
            and self.budget.used_bytes + extra > self.budget.max_bytes
        ):
            raise _PrefetchBudgetContention(needed)
        self.budget.used_bytes += extra
        self.held += extra
        self.loaded = needed


class PendingRequest:
    def __init__(self, request: dict, budget: _PrefetchByteBudget):
        self.request = request
        self.future = asyncio.get_running_loop().create_future()
        self.submit_time = time.time()
        self.queue_enter_time = self.submit_time
        self.prefetched_mm_items = None
        self.prefetched_bytes = 0
        self._budget = budget
        self._listeners = {}
        self._watched_scopes = ()
        self._cache = None
        self._task = None
        self.aborted_scope = None
        self.dispatched = False

    def release_prefetched(self) -> None:
        self.prefetched_mm_items = None
        self._budget.release(self.prefetched_bytes)
        self.prefetched_bytes = 0

    def watch_scopes(self, cache, scopes, task) -> None:
        self._task = task
        self._cache = cache
        self._watched_scopes = tuple(scopes)
        loop = asyncio.get_running_loop()
        for scope in self._watched_scopes:
            callback = partial(self._abort, scope)
            if not cache.add_scope_abort_listener(scope, loop, callback):
                self._abort(scope)
                break
            self._listeners[scope] = callback

    def _abort(self, scope) -> None:
        if self._task is not None:
            self.aborted_scope = scope
            self.release_prefetched()
            self._task.cancel()

    def close_listeners(self) -> None:
        self._task = None
        for scope, callback in self._listeners.items():
            self._cache.remove_scope_abort_listener(
                scope, asyncio.get_running_loop(), callback
            )
        self._listeners.clear()

    def check_live(self) -> bool:
        if self.aborted_scope is None and self._cache is not None:
            for scope in self._watched_scopes:
                if self._cache.is_scope_aborted(scope):
                    self.aborted_scope = scope
                    self.release_prefetched()
                    if not self.future.done():
                        self.future.set_exception(
                            server_module.BadRequestError(
                                f"Request image scope aborted: {scope}"
                            )
                        )
                    break
        return self.aborted_scope is None and not self.future.done()

    def begin_dispatch(self) -> bool:
        # A release from an I/O thread can precede its scheduled loop callback.
        self.close_listeners()
        self.dispatched = self.check_live()
        return self.dispatched


# VIDEO excluded: per-video preprocess kwargs (do_sample_frames, video_metadata)
# vary per request and can't merge into one HF processor call.
_BATCHABLE_MODALITIES = {Modality.IMAGE, Modality.AUDIO}
_KIMI_K3_DEFAULT_ENCODER_MAX_BATCH_SIZE = 2
_DP_RELEASE_AFTER_ENCODE = "release_after_encode"


def _has_mm_leaf(items) -> bool:
    if not isinstance(items, (list, tuple)):
        return True
    return any(_has_mm_leaf(item) for item in items)


def validate_encode_request(request: dict) -> Optional[str]:
    """Return a client-facing error before an encode request is dispatched."""
    if not isinstance(request, dict):
        return f"request is not a dict: {type(request).__name__}"

    req_id = request.get("req_id")
    if not isinstance(req_id, str) or not req_id:
        return "missing or invalid req_id"

    modality = request.get("modality")
    if not isinstance(modality, str):
        return "missing or invalid modality"
    try:
        Modality.from_str(modality)
    except ValueError:
        return f"unsupported modality: {modality}"

    mm_items = request.get("mm_items")
    if mm_items is None or not _has_mm_leaf(mm_items):
        return "missing or empty mm_items"

    num_parts = request.get("num_parts")
    part_idx = request.get("part_idx")
    if not isinstance(num_parts, int) or isinstance(num_parts, bool) or num_parts <= 0:
        return "num_parts must be a positive integer"
    if (
        not isinstance(part_idx, int)
        or isinstance(part_idx, bool)
        or part_idx < 0
        or part_idx >= num_parts
    ):
        return f"part_idx must be in [0, {num_parts})"

    hashes = request.get("hashes")
    if hashes is not None and not isinstance(hashes, (list, tuple)):
        return f"hashes must be a list, got {type(hashes).__name__}"
    return None


def _resolve_encoder_batch_policy(
    model_type: str,
    configured_max_batch_size: int,
    max_batch_size_is_explicit: bool,
) -> Tuple[int, bool]:
    """Return effective batch size and same-turn coalescing policy."""
    max_batch_size = max(1, int(configured_max_batch_size))
    coalesce_same_turn = model_type == "kimi_k3"
    if coalesce_same_turn and not max_batch_size_is_explicit:
        max_batch_size = min(max_batch_size, _KIMI_K3_DEFAULT_ENCODER_MAX_BATCH_SIZE)
    return max_batch_size, coalesce_same_turn


# Minimal 32x32 black PNG for health check dummy encode
MINIMUM_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="

# Minimal WAV: 16kHz mono 16-bit PCM, 160 samples (0.01s) of silence
MINIMUM_WAV_SILENCE_BASE64 = "UklGRmQBAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YUABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="


def _fail_pending(group: List["PendingRequest"], error: BaseException) -> None:
    for p in group:
        p.release_prefetched()
        if not p.future.done():
            p.future.set_exception(error)


class EncoderScheduler:
    """Aggregate concurrent /encode requests into bounded image/audio batches."""

    def __init__(
        self,
        encoder: "MMEncoder",
        send_sockets: List[zmq.Socket],
        max_batch_size: int,
        coalesce_same_turn: bool = False,
        request_timeout: float = server_module.ENCODER_REQ_TIMEOUT,
        max_prefetch_bytes: Optional[int] = None,
        max_prefetch_concurrency: Optional[int] = None,
    ):
        self.encoder = encoder
        self.send_sockets = send_sockets
        self.max_batch_size = max(1, int(max_batch_size))
        self.coalesce_same_turn = bool(coalesce_same_turn)
        self.request_timeout = max(1.0, float(request_timeout))
        self.pending_queue: asyncio.Queue[PendingRequest] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        # With the V4.1 switch on and no TP followers (no collective fixes the
        # dispatch order), a batch preprocesses while the previous one runs the
        # forward: one group in the forward, one preprocessing behind it.
        self.pipelined = not send_sockets and encoder.dsv41_epd
        self._group_slots = asyncio.Semaphore(2) if encoder.dsv41_epd else None
        self._group_tasks: Optional[Set[asyncio.Task]] = (
            set() if encoder.dsv41_epd else None
        )
        preprocessor = getattr(encoder, "preprocessor", None)
        if max_prefetch_bytes is None:
            cache = getattr(preprocessor, "request_image_cache", None)
            if cache is not None and cache.max_bytes > 0:
                max_prefetch_bytes = cache.max_bytes
            else:
                configured_mb = envs.SGLANG_ENCODER_REQUEST_IMAGE_CACHE_MB.get()
                max_prefetch_bytes = (
                    configured_mb if configured_mb > 0 else 256
                ) * 1024 * 1024
        self._prefetch_budget = _PrefetchByteBudget(max_prefetch_bytes)
        if max_prefetch_concurrency is None:
            remote_exec = getattr(preprocessor, "remote_io_executor", None) or getattr(
                preprocessor, "io_executor", None
            )
            remote_workers = getattr(remote_exec, "_max_workers", None)
            max_prefetch_concurrency = (
                int(remote_workers)
                if isinstance(remote_workers, int) and remote_workers > 0
                else 32
            )
        self._prefetch_concurrency = (
            asyncio.Semaphore(max_prefetch_concurrency)
            if max_prefetch_concurrency > 0
            else contextlib.nullcontext()
        )
        self._prepare_tasks: Set[asyncio.Task] = set()
        self._stopped = False

    def start(self) -> None:
        self._stopped = False
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._batch_worker())
            logger.info(
                "EncoderScheduler started with "
                f"max_batch_size={self.max_batch_size}, "
                f"coalesce_same_turn={self.coalesce_same_turn}"
            )

    async def stop(self) -> None:
        self._stopped = True
        for task in list(self._prepare_tasks):
            task.cancel()
        if self._prepare_tasks:
            await asyncio.gather(*self._prepare_tasks, return_exceptions=True)
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        if self._group_tasks is not None:
            for task in list(self._group_tasks):
                task.cancel()
            await asyncio.gather(*self._group_tasks, return_exceptions=True)
        # Reject any requests still queued so their HTTP handlers don't hang.
        while True:
            try:
                pending = self.pending_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            pending.release_prefetched()
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("EncoderScheduler stopped"))

    async def _prefetch_images(self, pending, leaves) -> None:
        budget = self._prefetch_budget
        reserved = 0
        pinned_hashes = {}
        try:
            while True:
                if not reserved:
                    await budget.wait_for_room()
                async with self._prefetch_concurrency:
                    if not reserved and not budget.has_room():
                        continue
                    attempt = _PrefetchAttempt(budget, reserved)
                    reserved = 0
                    try:
                        pending.prefetched_mm_items = (
                            await self.encoder.preprocessor.prefetch_request_images(
                                leaves,
                                on_image_loaded=attempt.charge_image,
                                pinned_hashes=pinned_hashes,
                            )
                        )
                    except _PrefetchBudgetContention as exc:
                        needed = exc.needed_bytes
                    else:
                        pending.prefetched_bytes = attempt.loaded
                        return
                    finally:
                        budget.release(attempt.held - pending.prefetched_bytes)
                await budget.reserve(needed)
                reserved = needed
        finally:
            budget.release(reserved)

    async def _prepare_and_queue(self, pending, leaves):
        if leaves is not None:
            await self._prefetch_images(pending, leaves)
        if self._stopped:
            pending.release_prefetched()
            raise RuntimeError("EncoderScheduler stopped")
        pending.queue_enter_time = time.time()
        self.pending_queue.put_nowait(pending)
        return await pending.future

    async def submit(self, request: dict) -> Tuple:
        if self._stopped:
            raise RuntimeError("EncoderScheduler stopped")
        pending = PendingRequest(request, self._prefetch_budget)
        preprocessor = getattr(self.encoder, "preprocessor", None)
        leaves, scopes = None, ()
        if (
            getattr(self.encoder, "dsv41_epd", False)
            and preprocessor is not None
            and validate_encode_request(request) is None
            and Modality.from_str(request["modality"]) == Modality.IMAGE
        ):
            leaves, scopes = preprocessor.remote_image_inputs(request["mm_items"])
            if self.send_sockets:
                # TP followers must process the same original inputs as rank 0.
                leaves = None
        try:
            if leaves is not None or scopes:
                task = asyncio.create_task(self._prepare_and_queue(pending, leaves))
                self._prepare_tasks.add(task)
                task.add_done_callback(self._prepare_tasks.discard)
                if scopes:
                    pending.watch_scopes(preprocessor.request_image_cache, scopes, task)
            else:
                pending.queue_enter_time = time.time()
                self.pending_queue.put_nowait(pending)
                task = pending.future
            return await asyncio.wait_for(task, timeout=self.request_timeout)
        except asyncio.CancelledError:
            if not pending.future.done():
                pending.future.cancel()
            if pending.aborted_scope is not None:
                raise server_module.BadRequestError(
                    f"Request image scope aborted: {pending.aborted_scope}"
                ) from None
            raise
        except asyncio.TimeoutError:
            if not pending.future.done():
                pending.future.cancel()
            req_id = request.get("req_id")
            record_failure = getattr(self.encoder, "record_early_failure", None)
            if callable(record_failure):
                record_failure(
                    req_id, "encoder batch timed out", int(HTTPStatus.GATEWAY_TIMEOUT)
                )
            await self.encoder.release_request(req_id)
            logger.error(
                f"EncoderScheduler.submit timed out after {self.request_timeout}s "
                f"for req_id={req_id}"
            )
            raise
        finally:
            pending.close_listeners()
            if not pending.dispatched:
                pending.release_prefetched()

    async def _collect_batch(self) -> List[PendingRequest]:
        batch = [await self.pending_queue.get()]
        first_modality = Modality.from_str(batch[0].request.get("modality", "image"))
        should_yield = (
            self.coalesce_same_turn
            and self.max_batch_size > 1
            and first_modality in _BATCHABLE_MODALITIES
        )
        if should_yield:
            # Let HTTP handlers that arrived in the same event-loop turn enqueue
            # before dispatch. Unlike a fixed sleep, this adds no millisecond-scale
            # tax to an isolated request.
            await asyncio.sleep(0)
        while len(batch) < self.max_batch_size:
            try:
                batch.append(self.pending_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _batch_worker(self) -> None:
        while True:
            batch: List[PendingRequest] = []
            try:
                batch = await self._collect_batch()
                groups: Dict[Modality, List[PendingRequest]] = defaultdict(list)
                for p in batch:
                    groups[
                        Modality.from_str(p.request.get("modality", "image"))
                    ].append(p)
                for modality, group in groups.items():
                    if self.pipelined:
                        await self._start_group(group, modality)
                    else:
                        await self._dispatch_group(group, modality)
            except asyncio.CancelledError:
                _fail_pending(batch, RuntimeError("EncoderScheduler stopped"))
                raise
            except Exception as e:
                logger.error(
                    f"Error in EncoderScheduler batch worker: {e}", exc_info=True
                )
                _fail_pending(batch, e)

    async def _start_group(self, group: List[PendingRequest], modality: Modality):
        """Hand a group to its own task once a pipeline slot is free."""
        await self._group_slots.acquire()
        task = asyncio.create_task(self._run_group(group, modality))
        self._group_tasks.add(task)
        task.add_done_callback(self._group_tasks.discard)

    async def _run_group(self, group: List[PendingRequest], modality: Modality):
        try:
            await self._dispatch_group(group, modality)
        except asyncio.CancelledError:
            _fail_pending(group, RuntimeError("EncoderScheduler stopped"))
            raise
        except Exception as e:
            logger.error(f"EncoderScheduler group failed: {e}", exc_info=True)
            _fail_pending(group, e)
        finally:
            self._group_slots.release()

    async def _dispatch_group(
        self,
        group: List[PendingRequest],
        modality: Modality,
        *,
        observe_queue_wait: bool = True,
    ) -> None:
        # A request may time out or have its scope aborted while queued. Never
        # start work that no caller can observe, or its eventual staged
        # embedding would have no owner.
        active: List[PendingRequest] = []
        for pending in group:
            is_live = (
                pending.begin_dispatch() if self.pipelined else pending.check_live()
            )
            if is_live:
                active.append(pending)
            else:
                pending.close_listeners()
                pending.release_prefetched()
        group = active
        if not group:
            return

        # Video can't fuse (per-video preprocess kwargs vary).
        if modality not in _BATCHABLE_MODALITIES:
            try:
                await self._dispatch_per_request(group, modality)
            finally:
                for p in group:
                    p.close_listeners()
                    p.release_prefetched()
            return

        # Drop structurally-bad requests before broadcasting; otherwise TP
        # workers would join batch_encode collectives that rank-0 has already
        # abandoned.
        valid: List[PendingRequest] = []
        for p in group:
            err = validate_encode_request(p.request)
            if err is None:
                valid.append(p)
                continue
            logger.error(f"Dropping req_id={p.request.get('req_id')} from batch: {err}")
            p.close_listeners()
            p.release_prefetched()
            if not p.future.done():
                p.future.set_exception(server_module.BadRequestError(err))
        if not valid:
            return
        group = valid
        orig_group = list(group)
        start = time.time()
        modality_str = modality.name.lower()
        if observe_queue_wait and server_module.encoder_metrics_collector is not None:
            for p in group:
                server_module.encoder_metrics_collector.observe_queue_wait(
                    max(0.0, start - p.queue_enter_time), modality=modality_str
                )
        try:
            try:
                if self.pipelined:
                    requests = [p.request for p in group]
                    prefetched_per_req = [p.prefetched_mm_items for p in group]
                    has_prefetched = any(
                        items is not None for items in prefetched_per_req
                    )
                    logger.info(
                        f"Dispatching batch of {len(group)} {modality.name} requests"
                    )
                    # The lock covers the forward only: health probes and the
                    # previous batch still exclude it, preprocessing does not.
                    extra_kwargs = (
                        {"prefetched_mm_items": prefetched_per_req}
                        if has_prefetched
                        else {}
                    )
                    results = await self.encoder.batch_encode(
                        requests,
                        modality,
                        compute_lock=self.encoder.encode_dispatch_lock,
                        **extra_kwargs,
                    )
                else:
                    group, results = await self._dispatch_under_lock(
                        group,
                        modality,
                        start,
                    )
                    if not group:
                        return
                if len(group) > 1:
                    logger.info(
                        f"Batch of {len(group)} {modality.name} requests completed in "
                        f"{(time.time() - start) * 1000:.1f}ms"
                    )
            except Exception as e:
                # batch_encode normally catches and returns errors via _stage_errors.
                # If it raised, rank-0 may have skipped a collective broadcast, leaving
                # TP workers stuck. Don't try to recover — fail every pending future
                # and let the client retry. Re-broadcasting would risk a deadlock.
                logger.error(f"batch_encode raised: {e}", exc_info=True)
                for p in group:
                    if not p.future.done():
                        p.future.set_exception(e)
                return

            if len(results) != len(group):
                err = RuntimeError(
                    f"batch_encode returned {len(results)} results for {len(group)} requests"
                )
                logger.error(str(err))
                for p in group:
                    if not p.future.done():
                        p.future.set_exception(err)
                return

            if len(group) > 1 and all(
                result[3] is not None
                and result[4] is not None
                and int(result[4]) == HTTPStatus.BAD_REQUEST
                for result in results
            ):
                logger.warning(
                    f"Retrying failed {modality.name} batch as {len(group)} "
                    "individual requests"
                )
                for pending in group:
                    await self._dispatch_group(
                        [pending], modality, observe_queue_wait=False
                    )
                return

            for p, result in zip(group, results):
                if not p.future.done():
                    p.future.set_result(result)
        finally:
            for p in orig_group:
                p.close_listeners()
                p.release_prefetched()

    async def _dispatch_under_lock(
        self,
        group: List[PendingRequest],
        modality: Modality,
        start: float,
    ) -> Tuple[List[PendingRequest], List[Tuple]]:
        # The scheduler is the sole owner of batched dispatch order. Keep the
        # collective broadcast and rank-0 execution under the same lock, while
        # allowing concurrent HTTP handlers to enqueue before waiting on their
        # individual futures.
        async with self.encoder.encode_dispatch_lock:
            live: List[PendingRequest] = []
            for p in group:
                if p.begin_dispatch():
                    live.append(p)
                else:
                    p.release_prefetched()
            if not live:
                return [], []

            requests = [p.request for p in live]
            prefetched_per_req = [p.prefetched_mm_items for p in live]
            has_prefetched = any(items is not None for items in prefetched_per_req)

            for sock in self.send_sockets:
                sock_send(
                    sock,
                    wrap_as_pickle(
                        {
                            "type": "batch_encode",
                            "modality": modality.name,
                            "requests": requests,
                            "enter_time": start,
                        }
                    ),
                )

            logger.info(
                f"Dispatching batch of {len(requests)} {modality.name} requests"
            )
            if has_prefetched and not self.send_sockets:
                results = await self.encoder.batch_encode(
                    requests, modality, prefetched_mm_items=prefetched_per_req
                )
            else:
                results = await self.encoder.batch_encode(requests, modality)
            return live, results

    async def _dispatch_per_request(
        self,
        group: List[PendingRequest],
        modality: Modality,
    ) -> None:
        modality_str = modality.name.lower()
        for p in group:
            if not p.check_live():
                p.release_prefetched()
                continue
            req = p.request
            try:
                if err := validate_encode_request(req):
                    raise server_module.BadRequestError(err)
                start = time.time()
                if server_module.encoder_metrics_collector is not None:
                    server_module.encoder_metrics_collector.observe_queue_wait(
                        max(0.0, start - p.queue_enter_time), modality=modality_str
                    )
                if self.pipelined:
                    result = await self.encoder.encode(
                        mm_items=req["mm_items"],
                        modality=modality,
                        req_id=req["req_id"],
                        num_parts=req["num_parts"],
                        part_idx=req["part_idx"],
                        hashes=req.get("hashes"),
                        compute_lock=self.encoder.encode_dispatch_lock,
                    )
                else:
                    async with self.encoder.encode_dispatch_lock:
                        if not p.begin_dispatch():
                            p.release_prefetched()
                            continue
                        for sock in self.send_sockets:
                            sock_send(sock, wrap_as_pickle(req))
                        result = await self.encoder.encode(
                            mm_items=req["mm_items"],
                            modality=modality,
                            req_id=req["req_id"],
                            num_parts=req["num_parts"],
                            part_idx=req["part_idx"],
                            hashes=req.get("hashes"),
                        )
                if not p.future.done():
                    p.future.set_result(result)
            except Exception as e:
                logger.error(
                    f"Per-request encode failed for req_id={req.get('req_id')}: {e}"
                )
                if not p.future.done():
                    p.future.set_exception(e)


@dataclass
class EncoderRuntime:
    """Current non-DP backend runtime.

    The Scheduler and rank-0 MMEncoder remain colocated.  TP followers use the
    existing ZMQ control path and are intentionally not split behind a new
    Scheduler/Worker IPC contract in this phase.
    """

    encoder: MMEncoder
    scheduler: EncoderScheduler
    send_sockets: List[zmq.Socket]
    zmq_context: zmq.Context
    tp_processes: List[mp.Process]

    def start(self) -> None:
        self.scheduler.start()

    async def stop(self) -> None:
        # Preserve the existing lifecycle: Uvicorn stops the Scheduler, while
        # daemon TP followers exit with their parent process.
        await self.scheduler.stop()


class DPDispatcher:
    """Routes encode requests across DP ranks by least-pending count."""

    def __init__(
        self,
        dp_size: int,
        dispatch_sockets: List,
        release_sockets: List,
        result_socket,
        worker_processes: List[mp.Process],
        enable_metrics: bool = False,
        labels: Optional[Dict[str, str]] = None,
    ):
        self.dp_size = dp_size
        self.dispatch_sockets = dispatch_sockets
        self.release_sockets = release_sockets
        self.result_socket = result_socket
        self.worker_processes = worker_processes
        # Key = req_id for encode/broadcast, or a per-control-request key for
        # Mooncake metadata waits, sends, and destination registrations.
        self.pending_futures: List[Dict[str, asyncio.Future]] = [
            {} for _ in range(dp_size)
        ]
        self.req_id_to_rank: Dict[str, int] = {}
        self._mapping_condition = asyncio.Condition()
        # Bounded history of recent failed /encode req_ids -> (status_code, msg)
        # so a racing or slightly late /scheduler_receive_url fails fast with the
        # encoder's original 400/504 instead of waiting 5s and returning 404.
        self._recent_encode_errors: OrderedDict[str, Tuple[int, str]] = OrderedDict()
        self._rr_counter = 0
        self._broadcast_counter = 0
        self._metadata_counter = 0
        self._dead_ranks: Set[int] = set()
        # req_id -> monotonic ts a mooncake mapping has waited for its /send.
        self._pending_send_at: Dict[str, float] = {}
        # Set when _result_listener gives up; makes alive_ranks report empty.
        self._listener_failed = False
        # The event loop only keeps weak references to tasks, so the long-lived
        # loops and fire-and-forget notifications need a strong reference.
        self.background_tasks: Set[asyncio.Task] = set()

        # Prometheus gauge: pending requests per DP rank. Lives in the main
        # process (the dispatcher), unlike the per-worker EncoderMetricsCollector.
        self.labels = dict(labels or {})
        self.pending_gauge = None
        if enable_metrics:
            from prometheus_client import Gauge

            self.pending_gauge = Gauge(
                name="sglang:encoder_dp_pending_requests",
                documentation="Number of pending requests per encoder DP rank.",
                labelnames=list(self.labels.keys()) + ["dp_rank"],
                multiprocess_mode="mostrecent",
            )

    @property
    def pending_counts(self) -> List[int]:
        return [len(d) for d in self.pending_futures]

    def _update_pending_gauge(self) -> None:
        """Push current pending counts to the Prometheus gauge (absolute set)."""
        if self.pending_gauge is not None:
            for i, c in enumerate(self.pending_counts):
                self.pending_gauge.labels(**self.labels, dp_rank=str(i)).set(c)

    @property
    def alive_ranks(self) -> List[int]:
        # Empty if the result listener died; else ranks not marked dead.
        if self._listener_failed:
            return []
        return [r for r in range(self.dp_size) if r not in self._dead_ranks]

    @property
    def all_ranks_alive(self) -> bool:
        # Strict health (only /health uses this); routing still degrades.
        return len(self.alive_ranks) == self.dp_size

    def start(self) -> None:
        logger.info(f"DP dispatcher started: {self.dp_size} ranks (all remote)")
        for coro in (
            self._result_listener(),
            self._worker_watchdog(),
            self._cleanup_stale_mappings(),
        ):
            task = asyncio.create_task(coro)
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    def _record_recent_encode_error(
        self, req_id: str, error_code: int, error_msg: str
    ) -> None:
        if not req_id:
            return
        self._recent_encode_errors[req_id] = (int(error_code), error_msg)
        self._recent_encode_errors.move_to_end(req_id)
        while len(self._recent_encode_errors) > server_module._MAX_EARLY_RELEASED_RIDS:
            self._recent_encode_errors.popitem(last=False)

    def _drop_pending_and_mapping(self, rank: int, req_id: str) -> None:
        # dispatch / broadcast failure: no follow-up /send expected.
        self.pending_futures[rank].pop(req_id, None)
        self.req_id_to_rank.pop(req_id, None)
        self._update_pending_gauge()

    def _release_abandoned_encode(self, rank: int, req_id: str) -> None:
        """Tell the owning worker to release an encode that lost its caller."""

        async def notify_worker() -> None:
            try:
                await async_sock_send(
                    self.release_sockets[rank],
                    wrap_as_pickle(
                        {"_dp_type": _DP_RELEASE_AFTER_ENCODE, "req_id": req_id}
                    ),
                )
            except Exception:
                logger.exception(
                    "Failed to retire abandoned encoder DP request %s on rank %s",
                    req_id,
                    rank,
                )

        task = asyncio.create_task(notify_worker())
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

    @staticmethod
    def _send_req_key(req_id: str, request: dict) -> str:
        """One in-flight /send future per decoder TP rank, keyed by the rank's
        ZMQ-ack endpoint; a retry from the same rank reuses the key."""
        endpoint = NetworkAddress(
            request["prefill_host"], request["embedding_port"]
        ).to_host_port_str()
        return f"{req_id}_send_{endpoint}"

    @staticmethod
    def _register_req_key(req_id: str, request: dict) -> str:
        return f"{req_id}_register_{request['receive_url']}"

    def _metadata_req_key(self, req_id: str) -> str:
        key = f"{req_id}_metadata_{self._metadata_counter}"
        self._metadata_counter += 1
        return key

    @staticmethod
    def _pending_req_info(key: str) -> Tuple[str, str]:
        marker_index, dp_type = max(
            (
                (key.rfind("_send_"), "send"),
                (key.rfind("_metadata_"), "wait_metadata"),
                (key.rfind("_register_"), "register_destinations"),
            ),
            key=lambda item: item[0],
        )
        if marker_index >= 0:
            return key[:marker_index], dp_type
        return key, "encode"

    def _fail_pending_for_rank(self, rank: int, reason: str, error_type: str) -> None:
        # Resolve a rank's outstanding futures with 503 so awaiters don't hang.
        pending = self.pending_futures[rank]
        for key, future in list(pending.items()):
            if not future.done():
                req_id, dp_type = self._pending_req_info(key)
                future.set_result(
                    {
                        "req_id": req_id,
                        "_dp_type": dp_type,
                        "content": None,
                        "_error": reason,
                        "_error_type": error_type,
                        "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
                    }
                )
            pending.pop(key, None)
        self._update_pending_gauge()

    def _fail_all_pending(self, reason: str, error_type: str) -> None:
        for rank in range(self.dp_size):
            self._fail_pending_for_rank(rank, reason, error_type)
        self.req_id_to_rank.clear()
        self._pending_send_at.clear()

    @staticmethod
    def _timeout_envelope(req_id: str, dp_type: str, reason: str) -> dict:
        return {
            "req_id": req_id,
            "_dp_type": dp_type,
            "content": None,
            "_error": reason,
            "_error_type": "TimeoutError",
            "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
        }

    async def dispatch(self, request: dict) -> dict:
        counts = self.pending_counts
        # Skip ranks whose worker process has died.
        alive_ranks = self.alive_ranks
        if not alive_ranks:
            raise server_module.MMError(
                "All encoder DP workers are dead.",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        min_p = min(counts[r] for r in alive_ranks)
        candidates = [r for r in alive_ranks if counts[r] == min_p]
        rank = candidates[self._rr_counter % len(candidates)]
        self._rr_counter += 1
        req_id = request["req_id"]
        dp_type = (
            request.get("_dp_type", "encode") if dsv41_sm90_on("epd") else "encode"
        )
        # Only an encode leaves state on the worker; releasing anything else
        # (preprocess_meta) would park its req_id in the abandoned set for good.
        releases_on_abandon = dp_type == "encode"
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][req_id] = future
        self._update_pending_gauge()
        dispatched = False
        logger.info(
            f"MM-Encoder DP dispatch: req_id={req_id}, "
            f"modality={request.get('modality', 'image')}, "
            f"dp_rank={rank}, pending={self.pending_counts}"
        )

        try:
            # Do not let concurrent metadata/destination control requests route
            # to this worker until the corresponding encode is enqueued first.
            # They share one PUSH socket, so releasing the condition after send
            # preserves the required order.
            async with self._mapping_condition:
                if dp_type == "encode":
                    self._recent_encode_errors.pop(req_id, None)
                self.req_id_to_rank[req_id] = rank
                try:
                    await async_sock_send(
                        self.dispatch_sockets[rank], wrap_as_pickle(request)
                    )
                    dispatched = True
                except BaseException:
                    self._drop_pending_and_mapping(rank, req_id)
                    self._mapping_condition.notify_all()
                    raise
                self._mapping_condition.notify_all()
            # An alive-but-stuck worker (NCCL deadlock etc.) wouldn't trip
            # the watchdog, so bound the wait explicitly.
            return await asyncio.wait_for(
                future, timeout=server_module.ENCODER_REQ_TIMEOUT
            )
        except asyncio.TimeoutError:
            reason = (
                f"Encoder DP rank={rank} timed out after "
                f"{server_module.ENCODER_REQ_TIMEOUT}s"
            )
            if dispatched and releases_on_abandon:
                self._release_abandoned_encode(rank, req_id)
            self._drop_pending_and_mapping(rank, req_id)
            if dp_type == "encode":
                self._record_recent_encode_error(
                    req_id, int(HTTPStatus.GATEWAY_TIMEOUT), reason
                )
                async with self._mapping_condition:
                    self._mapping_condition.notify_all()
            return self._timeout_envelope(req_id, dp_type, reason)
        except BaseException:
            if dispatched and releases_on_abandon:
                self._release_abandoned_encode(rank, req_id)
            self._drop_pending_and_mapping(rank, req_id)
            raise

    async def dispatch_register_destinations(self, request: dict) -> dict:
        """Route a scheduler receive URL to the DP worker owning ``req_id``."""
        req_id = request["req_id"]
        deadline = time.monotonic() + min(5.0, server_module.ENCODER_REQ_TIMEOUT)
        async with self._mapping_condition:
            while req_id not in self.req_id_to_rank:
                recent_err = self._recent_encode_errors.get(req_id)
                if recent_err is not None:
                    err_code, err_msg = recent_err
                    return {
                        "req_id": req_id,
                        "_error": err_msg,
                        "_error_code": err_code,
                    }
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
                try:
                    await asyncio.wait_for(
                        self._mapping_condition.wait(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
            rank = self.req_id_to_rank[req_id]

        if rank in self._dead_ranks:
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before URL registration",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }

        key = self._register_req_key(req_id, request)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        worker_request = {
            **request,
            "_dp_type": "register_destinations",
            "_dp_register_key": key,
        }
        try:
            await async_sock_send(
                self.dispatch_sockets[rank], wrap_as_pickle(worker_request)
            )
            return await asyncio.wait_for(
                future, timeout=server_module.ENCODER_REQ_TIMEOUT
            )
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            return self._timeout_envelope(
                req_id,
                "register_destinations",
                f"Encoder DP rank={rank} URL registration timed out after "
                f"{server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            raise

    async def dispatch_wait_metadata(self, request: dict) -> dict:
        """Wait for metadata in the DP worker that owns ``req_id``.

        The worker-local registry publishes preprocessing metadata before the
        encoder forward. Keeping the wait in that process preserves Mooncake's
        early landing-buffer allocation in DP mode.
        """
        req_id = request["req_id"]
        deadline = time.monotonic() + min(5.0, server_module.ENCODER_REQ_TIMEOUT)
        async with self._mapping_condition:
            while req_id not in self.req_id_to_rank:
                recent_err = self._recent_encode_errors.get(req_id)
                if recent_err is not None:
                    err_code, err_msg = recent_err
                    return {
                        "req_id": req_id,
                        "_error": err_msg,
                        "_error_code": err_code,
                    }
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
                try:
                    await asyncio.wait_for(
                        self._mapping_condition.wait(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
            rank = self.req_id_to_rank[req_id]

        if rank in self._dead_ranks:
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before metadata became ready",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }

        key = self._metadata_req_key(req_id)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        worker_request = {
            **request,
            "_dp_type": "wait_metadata",
            "_dp_metadata_key": key,
        }
        try:
            await async_sock_send(
                self.dispatch_sockets[rank], wrap_as_pickle(worker_request)
            )
            return await asyncio.wait_for(
                future, timeout=server_module.ENCODER_REQ_TIMEOUT
            )
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            return self._timeout_envelope(
                req_id,
                "wait_metadata",
                f"Encoder DP rank={rank} metadata wait timed out after "
                f"{server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            raise

    async def dispatch_send(self, request: dict) -> dict:
        req_id = request["req_id"]
        # /send arrived → stop tracking it for stale-mapping GC.
        self._pending_send_at.pop(req_id, None)
        if self._listener_failed:
            return {
                "req_id": req_id,
                "_error": "encoder DP result listener stopped; cannot route /send",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }
        rank = self.req_id_to_rank.get(req_id)
        if rank is None:
            logger.warning(
                f"MM-Encoder dispatch_send: unknown req_id={req_id}, "
                f"cannot route to worker"
            )
            return {"req_id": req_id, "_error": f"Unknown req_id: {req_id}"}
        if rank in self._dead_ranks:
            # Worker died between encode and /send; embedding is gone.
            self.req_id_to_rank.pop(req_id, None)
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before /send for req_id={req_id}",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }
        key = self._send_req_key(req_id, request)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        request["_dp_type"] = "send"
        request["_dp_send_key"] = key
        logger.info(
            f"MM-Encoder DP dispatch_send: req_id={req_id}, "
            f"dp_rank={rank}, send_key={key}, pending={self.pending_counts}"
        )
        try:
            await async_sock_send(self.dispatch_sockets[rank], wrap_as_pickle(request))
            return await asyncio.wait_for(
                future, timeout=server_module.ENCODER_REQ_TIMEOUT
            )
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            # Siblings still route via req_id_to_rank; the stale sweep evicts it.
            self._pending_send_at[req_id] = time.monotonic()
            return self._timeout_envelope(
                req_id,
                "send",
                f"Encoder DP rank={rank} /send timed out after {server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._update_pending_gauge()
            self._pending_send_at[req_id] = time.monotonic()
            raise

    async def broadcast(
        self, request: dict, timeout: Optional[float] = None
    ) -> List[dict]:
        # Skip dead ranks: a PUSH to a gone worker would just buffer and then
        # surface as a spurious per-rank timeout. All dead → 503 (same as
        # dispatch), which the profile endpoints turn into an HTTP error.
        eff_timeout = (
            timeout if timeout is not None else server_module.ENCODER_REQ_TIMEOUT
        )
        alive_ranks = self.alive_ranks
        if not alive_ranks:
            raise server_module.MMError(
                "All encoder DP workers are dead.",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        batch_id = self._broadcast_counter
        self._broadcast_counter += 1
        rank_keys: List[Tuple[int, str]] = []
        futures: List[asyncio.Future] = []
        dp_type = request.get("_dp_type", "unknown")
        try:
            for rank in alive_ranks:
                req_id = f"_broadcast_{batch_id}_{rank}"
                future = asyncio.get_running_loop().create_future()
                self.pending_futures[rank][req_id] = future
                self.req_id_to_rank[req_id] = rank
                rank_keys.append((rank, req_id))
                request_copy = {**request, "req_id": req_id}
                await async_sock_send(
                    self.dispatch_sockets[rank], wrap_as_pickle(request_copy)
                )
                futures.append(future)
            # Concurrent wait → total bounded by eff_timeout, not
            # dp_size × eff_timeout.
            outcomes = await asyncio.gather(
                *(asyncio.wait_for(fut, timeout=eff_timeout) for fut in futures),
                return_exceptions=True,
            )
            results: List[dict] = []
            for (rank, req_id), outcome in zip(rank_keys, outcomes):
                if isinstance(outcome, asyncio.TimeoutError):
                    self._drop_pending_and_mapping(rank, req_id)
                    results.append(
                        self._timeout_envelope(
                            req_id,
                            dp_type,
                            f"Encoder DP rank={rank} broadcast timed out "
                            f"after {eff_timeout}s",
                        )
                    )
                elif isinstance(outcome, BaseException):
                    self._drop_pending_and_mapping(rank, req_id)
                    raise outcome
                else:
                    results.append(outcome)
            return results
        except BaseException:
            for rank, req_id in rank_keys:
                self._drop_pending_and_mapping(rank, req_id)
            raise

    async def _worker_watchdog(self) -> None:
        # proc.sentinel becomes readable on process exit; fail this rank's
        # pending futures so awaiters don't hang on a dead worker.
        loop = asyncio.get_running_loop()
        watch: Dict[int, asyncio.Future] = {}
        for rank, proc in enumerate(self.worker_processes):
            fut: asyncio.Future = loop.create_future()

            # add_reader is level-triggered, so remove_reader inside the
            # callback to avoid spinning every loop iteration.
            def _on_exit(r=rank, f=fut, p=proc, lp=loop):
                try:
                    lp.remove_reader(p.sentinel)
                except (ValueError, OSError):
                    pass
                if not f.done():
                    f.set_result(r)

            try:
                loop.add_reader(proc.sentinel, _on_exit)
            except (ValueError, OSError):
                continue
            watch[rank] = fut

        while watch:
            done, _ = await asyncio.wait(
                watch.values(), return_when=asyncio.FIRST_COMPLETED
            )
            for fut in done:
                rank = fut.result()
                proc = self.worker_processes[rank]
                logger.error(
                    f"DP worker rank={rank} (pid={proc.pid}) exited "
                    f"with code={proc.exitcode}; failing pending requests"
                )
                self._dead_ranks.add(rank)
                reason = f"DP worker rank={rank} died (exitcode={proc.exitcode})"
                self._fail_pending_for_rank(rank, reason, "WorkerDied")
                self.req_id_to_rank = {
                    r: rk for r, rk in self.req_id_to_rank.items() if rk != rank
                }
                watch.pop(rank, None)

    async def _result_listener(self) -> None:
        # Bounded back-off + give-up so a torn-down context exits in ~3s
        # rather than spinning forever on recv errors.
        consecutive_errors = 0
        while True:
            try:
                msg = await async_sock_recv(self.result_socket)
                consecutive_errors = 0
            except asyncio.CancelledError:
                raise
            except Exception:
                consecutive_errors += 1
                logger.error("_result_listener recv error", exc_info=True)
                if consecutive_errors >= 30:
                    logger.error(
                        "_result_listener giving up after 30 consecutive errors"
                    )
                    self._listener_failed = True
                    self._fail_all_pending(
                        "encoder DP result listener stopped after repeated recv errors",
                        "ResultListenerStopped",
                    )
                    return
                await asyncio.sleep(min(0.1 * consecutive_errors, 1.0))
                continue
            if not isinstance(msg, dict):
                logger.error(
                    "_result_listener received a non-dict envelope (%s); dropping",
                    type(msg).__name__,
                )
                continue
            req_id = msg.get("req_id", "")
            dp_type = msg.get("_dp_type", "encode")
            if dp_type == "send":
                key = msg.get("_dp_send_key")
                if key is None:
                    # Workers always echo the key; never fall back to req_id,
                    # which would wrongly resolve the encode future.
                    logger.warning(
                        f"_result_listener: send envelope without _dp_send_key "
                        f"for req_id={req_id}, dropping"
                    )
                    continue
            elif dp_type == "register_destinations":
                key = msg.get("_dp_register_key")
                if key is None:
                    logger.warning(
                        f"_result_listener: URL registration envelope without "
                        f"_dp_register_key for req_id={req_id}, dropping"
                    )
                    continue
            elif dp_type == "wait_metadata":
                key = msg.get("_dp_metadata_key")
                if key is None:
                    logger.warning(
                        f"_result_listener: metadata envelope without "
                        f"_dp_metadata_key for req_id={req_id}, dropping"
                    )
                    continue
            else:
                key = req_id
            rank = self.req_id_to_rank.get(req_id)
            if rank is None or key not in self.pending_futures[rank]:
                logger.warning(
                    f"_result_listener: no pending future for "
                    f"req_id={req_id}, dp_type={dp_type}, key={key}, dropping"
                )
                continue
            future = self.pending_futures[rank].pop(key)
            self._update_pending_gauge()
            # Each decoder TP rank sends against the same req_id, so dropping the
            # mapping on the first /send leaves the siblings unroutable. Refresh
            # the timestamp instead and let the stale-mapping sweep evict it.
            register_prefix = f"{req_id}_register_"
            has_pending_registration = any(
                pending_key.startswith(register_prefix)
                for pending_key in self.pending_futures[rank]
            )
            metadata_prefix = f"{req_id}_metadata_"
            has_pending_metadata = any(
                pending_key.startswith(metadata_prefix)
                for pending_key in self.pending_futures[rank]
            )
            keep_mapping = (
                dp_type in ("send", "register_destinations", "wait_metadata")
                or (dp_type == "encode" and msg.get("content") is not None)
                or has_pending_registration
                or has_pending_metadata
            )
            if dp_type == "send" or (
                dp_type == "encode" and msg.get("content") is not None
            ):
                self._pending_send_at[req_id] = time.monotonic()
            if not keep_mapping:
                self.req_id_to_rank.pop(req_id, None)
            if dp_type == "encode" and msg.get("_error") is not None:
                err_code = int(
                    msg.get("_error_code") or HTTPStatus.INTERNAL_SERVER_ERROR
                )
                self._record_recent_encode_error(req_id, err_code, str(msg["_error"]))
                async with self._mapping_condition:
                    self._mapping_condition.notify_all()
            try:
                future.set_result(msg)

            except asyncio.InvalidStateError:
                logger.warning(
                    f"_result_listener: future already done for "
                    f"req_id={req_id}, dp_type={dp_type}, key={key}"
                )

            if dp_type == "register_destinations":
                encode_still_pending = req_id in self.pending_futures[rank]
                other_registration_pending = any(
                    pending_key.startswith(register_prefix)
                    for pending_key in self.pending_futures[rank]
                )
                if not encode_still_pending and not other_registration_pending:
                    self.req_id_to_rank.pop(req_id, None)
            elif dp_type == "wait_metadata":
                encode_still_pending = req_id in self.pending_futures[rank]
                other_metadata_pending = any(
                    pending_key.startswith(metadata_prefix)
                    for pending_key in self.pending_futures[rank]
                )
                if (
                    not encode_still_pending
                    and not other_metadata_pending
                    and req_id not in self._pending_send_at
                ):
                    self.req_id_to_rank.pop(req_id, None)

    async def _cleanup_stale_mappings(self) -> None:
        # Evict req_id->rank mappings whose /send never came. The worker frees
        # its own embedding via the send_timeout cleanup scheduled at encode,
        # so both sides key off the same timeout.
        ttl = envs.SGLANG_ENCODER_SEND_TIMEOUT.get()
        interval = max(ttl / 4, 30)
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            stale = [rid for rid, ts in self._pending_send_at.items() if now - ts > ttl]
            for rid in stale:
                self._pending_send_at.pop(rid, None)
                self.req_id_to_rank.pop(rid, None)
            if stale:
                logger.warning(
                    f"Evicted {len(stale)} stale encoder DP /send mapping(s) "
                    f"with no /send within {ttl}s"
                )


async def _push_embedding_to_prefill(
    enc: MMEncoder,
    request: dict,
    *,
    background_url_send: bool = False,
) -> None:
    """Deliver a staged ZMQ result and release it after the send completes."""
    req_id = request["req_id"]
    backend = enc.transfer_backend

    if backend == "mooncake":
        return

    if backend == "zmq_to_scheduler" and request.get("embedding_port") is None:
        send_coro = enc.send_with_url(req_id=req_id)
        if background_url_send:
            enc._create_background_task(send_coro)
        else:
            await send_coro
        return

    if backend == "zmq_to_tokenizer":
        try:
            await enc.send(
                req_id=req_id,
                prefill_host=request["prefill_host"],
                embedding_port=request["embedding_port"],
            )
        finally:
            await enc.release_request(req_id)
        return

    if backend == "zmq_to_scheduler":
        ports = request["embedding_port"]
        assert isinstance(ports, list)
        try:
            await asyncio.gather(
                *(
                    enc.send(
                        req_id=req_id,
                        prefill_host=request["prefill_host"],
                        embedding_port=p,
                    )
                    for p in ports
                )
            )
        finally:
            await enc.release_request(req_id)


async def send_staged_embedding(
    enc: MMEncoder,
    request: dict,
    *,
    release_without_count: bool,
) -> bool:
    """Send one Mooncake embedding and retire its state on any failure."""
    req_id = request["req_id"]
    try:
        sent = await enc.send(
            req_id=req_id,
            prefill_host=request["prefill_host"],
            embedding_port=request["embedding_port"],
            session_id=request["session_id"],
            buffer_address=request["buffer_address"],
        )
        if not sent:
            return False

        receive_count = request.get("receive_count")
        if receive_count:
            destination_endpoint = NetworkAddress(
                request["prefill_host"], request["embedding_port"]
            ).to_host_port_str()
            await server_module.meta_registry.note_send_done(
                req_id, receive_count, destination_endpoint
            )
        elif release_without_count:
            await enc.release_request(req_id)
        return True
    except BaseException as error:
        try:
            await enc.release_request(req_id)
        except Exception as cleanup_error:
            if sys.version_info >= (3, 11):
                error.add_note(f"Failed to release encoder request: {cleanup_error}")
            else:
                logger.exception(
                    "Failed to release encoder request %s after send failure", req_id
                )
        raise


def _record_pipeline_result(modality: Modality, status: str) -> None:
    if server_module.encoder_metrics_collector is not None:
        server_module.encoder_metrics_collector.inc_requests_total(
            modality=modality.name.lower(), status=status
        )


async def _publish_pipeline_error(
    req_id: str, error_msg: str, error_code: Optional[int]
) -> bool:
    """Report a request error without letting reporting block cleanup."""
    try:
        await server_module.meta_registry.publish(
            req_id, 0, 0, 0, error=error_msg, error_code=error_code
        )
        return True
    except Exception:
        logger.exception("Failed to publish encoder error for req_id=%s", req_id)
        return False


async def _release_failed_request(
    enc: MMEncoder,
    req_id: str,
    *,
    preserve_metadata: bool = False,
) -> None:
    """Release request resources without hiding the original request error."""
    try:
        await enc.release_request(req_id, preserve_metadata=preserve_metadata)
    except Exception:
        logger.exception("Failed to release encoder resources for req_id=%s", req_id)


async def _run_dispatched_encode(
    enc: MMEncoder, request: dict, modality: Modality
) -> Tuple:
    """Finish TP encode collectives before propagating caller cancellation."""
    encode_task = asyncio.create_task(
        enc.encode(
            mm_items=request["mm_items"],
            modality=modality,
            req_id=request["req_id"],
            num_parts=request["num_parts"],
            part_idx=request["part_idx"],
            hashes=request.get("hashes"),
        )
    )
    return await await_task_completion_on_cancel(
        encode_task, f"Encoder request {request['req_id']}"
    )


async def execute_encode_pipeline(
    enc: MMEncoder,
    sched: Optional[EncoderScheduler],
    request: dict,
    *,
    send_sockets: Optional[List[zmq.Socket]] = None,
) -> Optional[dict]:
    """Run the shared HTTP/DP and Mooncake/ZMQ request lifecycle.

    Every backend publishes preprocess metadata. Mooncake has early consumers
    and keeps the result until follow-up /send calls complete. ZMQ has no early
    consumer: it waits for encode, sends the embedding, releases it, then returns.
    """
    if err := validate_encode_request(request):
        raise server_module.BadRequestError(err)
    request.pop("_prefetched_mm_items", None)
    req_id = request["req_id"]
    time_stats_json = request.pop("time_stats_json", None)
    time_stats = EncoderReqTimeStats()
    if time_stats_json:
        time_stats.decode_json(time_stats_json)
    request["enter_time"] = time.time()
    modality = Modality.from_str(request["modality"])
    modality_str = modality.name.lower()
    time_stats.modality = modality_str
    time_stats.set_metrics_collector(server_module.encoder_metrics_collector)
    backend = enc.transfer_backend
    clear_early = getattr(enc, "_clear_early_released", None)
    if callable(clear_early):
        clear_early(req_id)
    image_cache = enc.request_image_cache
    if image_cache is not None and modality == Modality.IMAGE:
        image_cache.track_request(req_id, request["mm_items"], "encode")

    if server_module.encoder_metrics_collector is not None:
        server_module.encoder_metrics_collector.inc_requests_received(
            modality=modality_str
        )

    time_stats.set_mm_encode_start_time()
    try:
        if sched is not None and modality in _BATCHABLE_MODALITIES:
            result = await sched.submit(request)
        elif send_sockets is not None:
            # Non-batched requests still own their collective dispatch order
            # directly; batched requests take this lock in _dispatch_group.
            # Locking direct dispatch together with the rank0 await keeps its
            # NCCL launch order matching the ZMQ dispatch order rank>0 sees.
            async with enc.encode_dispatch_lock:
                for socket in send_sockets:
                    sock_send(socket, wrap_as_pickle(request))
                result = await _run_dispatched_encode(enc, request, modality)
        else:
            result = await enc.encode(
                mm_items=request["mm_items"],
                modality=modality,
                req_id=request["req_id"],
                num_parts=request["num_parts"],
                part_idx=request["part_idx"],
                hashes=request.get("hashes"),
            )
    except asyncio.CancelledError:
        error_msg = "encoder request cancelled"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        try:
            await asyncio.shield(enc.release_request(req_id))
        except Exception:
            logger.exception("Failed to release cancelled encoder request %s", req_id)
        _record_pipeline_result(modality, "error")
        raise
    except asyncio.TimeoutError:
        error_msg = "encoder batch timed out"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        record_failure = getattr(enc, "record_early_failure", None)
        if callable(record_failure):
            record_failure(req_id, error_msg, int(HTTPStatus.GATEWAY_TIMEOUT))
        error_published = await _publish_pipeline_error(
            req_id, error_msg, HTTPStatus.GATEWAY_TIMEOUT
        )
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise
    except Exception as e:
        error_msg = str(e)
        err_code = int(
            e.code if isinstance(e, MMError) else HTTPStatus.INTERNAL_SERVER_ERROR
        )
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        record_failure = getattr(enc, "record_early_failure", None)
        if callable(record_failure):
            record_failure(req_id, error_msg, err_code)
        error_published = await _publish_pipeline_error(
            req_id, error_msg, e.code if isinstance(e, MMError) else None
        )
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise

    nbytes, embedding_len, embedding_dim, error_msg, error_code = result
    if error_msg:
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        record_failure = getattr(enc, "record_early_failure", None)
        if callable(record_failure):
            record_failure(
                req_id,
                error_msg,
                int(error_code or HTTPStatus.INTERNAL_SERVER_ERROR),
            )
        error_published = await _publish_pipeline_error(req_id, error_msg, error_code)
        if backend == "mooncake":
            await _release_failed_request(
                enc,
                req_id,
                preserve_metadata=error_published,
            )
        else:
            try:
                await _push_embedding_to_prefill(
                    enc,
                    request,
                    background_url_send=True,
                )
            except Exception as send_err:
                logger.error(
                    f"Error-send failed for req_id={req_id}: {send_err}",
                    exc_info=True,
                )
                await _release_failed_request(enc, req_id)
        _record_pipeline_result(modality, "error")
        raise MMError(error_msg, code=error_code or HTTPStatus.INTERNAL_SERVER_ERROR)

    time_stats.set_mm_encode_end_time()
    try:
        # Publish the actual result for every backend. ZMQ does not consume this
        # early and removes it when its synchronous send releases the request.
        await server_module.meta_registry.publish(
            req_id, nbytes, embedding_len, embedding_dim
        )

        if backend == "mooncake":
            request.pop("mm_items", None)
            request.update(
                embedding_size=nbytes,
                embedding_len=embedding_len,
                embedding_dim=embedding_dim,
            )
            content = request
        else:
            await _push_embedding_to_prefill(enc, request)
            content = None
    except Exception as e:
        time_stats.trace_ctx.abort(abort_info={"reason": str(e)})
        await enc.release_request(req_id)
        _record_pipeline_result(modality, "error")
        raise

    _record_pipeline_result(modality, "success")
    return content


async def _dp_worker_health_encode(enc: MMEncoder) -> None:
    """Functional health probe run on a DP worker.

    Process-liveness (proc.sentinel) can't see a worker that's alive but
    wedged — hung GPU, NCCL deadlock, stalled ZMQ, or a blocked event loop.
    When idle, run a tiny dummy encode to exercise the VIT forward and surface
    those stalls. No prefill destination: the embedding is discarded, mirroring
    the non-DP /health path. Raises on encode failure so the worker envelope
    carries ``_error`` back to the dispatcher.
    """
    if enc.supports_modality(Modality.IMAGE):
        mm_items = [f"data:image/png;base64,{MINIMUM_PNG_PICTURE_BASE64}"]
        modality = Modality.IMAGE
    elif enc.supports_modality(Modality.AUDIO):
        mm_items = [f"data:audio/wav;base64,{MINIMUM_WAV_SILENCE_BASE64}"]
        modality = Modality.AUDIO
    else:
        # No processor → can't functionally probe; liveness alone is healthy.
        return None

    # uuid keeps rids unique across workers; a bare time.time() can collide.
    req_id = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"
    try:
        async with enc.encode_dispatch_lock:
            # Traffic may have started while the probe waited for the lock.
            if enc.has_pending_embeddings():
                return None
            _, _, _, error_msg, error_code = await enc.encode(
                mm_items=mm_items,
                modality=modality,
                req_id=req_id,
                num_parts=1,
                part_idx=0,
            )
    finally:
        # Never leave the dummy embedding sitting in the send map.
        await enc.release_request(req_id)

    if error_msg:
        raise MMError(error_msg, code=error_code or HTTPStatus.INTERNAL_SERVER_ERROR)


async def _dp_worker_handle_profile(
    enc: MMEncoder, dp_rank: int, dp_type: str, request: dict
) -> dict:
    prefix = f"dp_rank={dp_rank}: "
    if dp_type == "start_profile":
        req = request.get("profile_req") or ProfileReq()
        req.req_type = ProfileReqType.START_PROFILE
        ok, msg = enc.profiler.start(req)
        detail = (
            f"started profiling, output_dir={enc.profiler.output_dir}" if ok else msg
        )
    else:  # stop_profile
        ok, msg = enc.profiler.stop()
        detail = "stopped profiling" if ok else msg
    return {"ok": ok, "msg": prefix + detail}


async def _dp_worker_handle_request(
    enc: MMEncoder,
    sched: EncoderScheduler,
    send_sock,
    send_lock: asyncio.Lock,
    dp_rank: int,
    request: dict,
    dp_type: str,
) -> None:
    t0 = time.time()
    try:
        if dp_type in ("start_profile", "stop_profile"):
            content = await _dp_worker_handle_profile(enc, dp_rank, dp_type, request)
        elif dp_type == "health_encode":
            content = await _dp_worker_health_encode(enc)
        elif dp_type == "release_request_images":
            if not enc.dsv41_epd or enc.preprocessor.request_image_cache is None:
                raise MMError(
                    "request image cache is disabled", code=HTTPStatus.NOT_FOUND
                )
            cache = enc.preprocessor.request_image_cache
            cache.release_scope(request["scope"])
            content = cache.stats()
        elif dp_type == "preprocess_meta":
            if not enc.dsv41_epd:
                raise MMError(
                    "preprocess_meta is disabled", code=HTTPStatus.NOT_FOUND
                )
            content = await enc.preprocess_meta(request)
        elif dp_type == "register_destinations":
            await enc.register_embedding_destinations(
                request["req_id"],
                request["receive_count"],
                [request["receive_url"]],
            )
            content = None
        elif dp_type == "wait_metadata":
            try:
                content = await server_module.meta_registry.wait(request["req_id"])
            except asyncio.TimeoutError as e:
                raise MMError(
                    "encode metadata not ready", code=HTTPStatus.GATEWAY_TIMEOUT
                ) from e
        elif dp_type == "send":
            req_id = request["req_id"]
            sent = await send_staged_embedding(
                enc,
                request,
                release_without_count=True,
            )
            if not sent:
                # Error envelope, not 200 + phantom count: the decoder must
                # fail fast instead of waiting for a ZMQ ack that never comes.
                raise MMError(
                    f"no staged embedding for /send req_id={req_id} (already released)"
                )
            content = None
        else:
            content = await execute_encode_pipeline(enc, sched, request)

        logger.info(
            f"MM-Encoder [dp_rank={dp_rank}] {dp_type} done: "
            f"req_id={request.get('req_id', '?')}, "
            f"modality={request.get('modality', 'image')}, "
            f"cost={(time.time() - t0) * 1000:.1f}ms"
        )
        envelope = {
            "req_id": request.get("req_id", ""),
            "_dp_type": dp_type,
            "content": content,
        }
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]
    except Exception as e:
        is_timeout = isinstance(e, asyncio.TimeoutError) and not isinstance(e, MMError)
        err_msg = (
            "encoder batch timed out"
            if is_timeout
            else (str(e) or type(e).__name__)
        )
        logger.error(
            f"DP worker {dp_rank} error on {dp_type} "
            f"req_id={request.get('req_id', '?')}: {err_msg}",
            exc_info=True,
        )
        # Only MMError carries an HTTP status in this protocol. Third-party
        # exceptions may expose a callable ``code`` attribute (for example
        # gRPC errors), which must not make error reporting fail a second time.
        if isinstance(e, MMError):
            err_code = int(e.code)
        elif is_timeout:
            err_code = int(HTTPStatus.GATEWAY_TIMEOUT)
        else:
            err_code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
        envelope = {
            "req_id": request.get("req_id", ""),
            "_dp_type": dp_type,
            "content": None,
            "_error": err_msg,
            "_error_type": type(e).__name__,
            "_error_code": err_code,
        }
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]

    # pyzmq async send isn't safe for concurrent senders.
    try:
        async with send_lock:
            await async_sock_send(send_sock, wrap_as_pickle(envelope))
    except Exception:
        logger.error(
            f"DP worker {dp_rank} failed to send envelope for "
            f"req_id={request.get('req_id', '?')}",
            exc_info=True,
        )


async def _retire_abandoned_encode(
    enc: MMEncoder,
    encode_task: Optional[asyncio.Task],
    req_id: str,
) -> None:
    """Retire an abandoned request without interrupting its encode work."""
    try:
        if encode_task is None or not encode_task.done():
            await enc.abandon_request(req_id)
        else:
            await enc.release_request(req_id)
    except Exception:
        logger.exception("Failed to release abandoned encoder DP request %s", req_id)


async def run_dp_worker(
    server_args: ServerArgs,
    dp_rank: int,
    gpu_id: int,
    dispatch_path: str,
    release_path: str,
    result_path: str,
):
    logger.info(
        f"DP worker {dp_rank} starting on gpu_id={gpu_id} "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})"
    )

    # gpu_id is the device chosen by maybe_reindex_device_id in the parent:
    # 0 when CVD is pinned to one GPU, else the absolute id.
    enc = MMEncoder(
        server_args,
        dist_init_method=f"tcp://127.0.0.1:{get_free_port()}",
        rank=0,
        gpu_id=gpu_id,
    )

    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()
        labels = {
            "model_name": get_serving().served_model_name,
            "dp_rank": str(dp_rank),
        }
        if get_observability().extra_metric_labels:
            labels.update(get_observability().extra_metric_labels)
        server_module.encoder_metrics_collector = EncoderMetricsCollector(labels)

    max_batch_size, coalesce_same_turn = _resolve_encoder_batch_policy(
        enc.model_type,
        ENCODER_MAX_BATCH_SIZE,
        ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    )
    sched = EncoderScheduler(
        encoder=enc,
        send_sockets=[],
        max_batch_size=max_batch_size,
        coalesce_same_turn=coalesce_same_turn,
    )

    ctx = zmq.asyncio.Context(2)
    recv_sock = get_zmq_socket(ctx, zmq.PULL, dispatch_path, False)
    release_sock = get_zmq_socket(ctx, zmq.PULL, release_path, False)
    send_sock = get_zmq_socket(ctx, zmq.PUSH, result_path, False)
    send_lock = asyncio.Lock()
    inflight: Set[asyncio.Task] = set()
    encode_tasks: Dict[str, asyncio.Task] = {}
    release_tasks: Set[asyncio.Task] = set()

    async def listen_for_releases() -> None:
        # Cleanup must not wait behind the bounded encode queue: under a
        # cancellation burst every normal worker slot may already be occupied.
        while True:
            try:
                request = await async_sock_recv(release_sock)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(f"DP worker {dp_rank} release recv error", exc_info=True)
                continue
            if not isinstance(request, dict) or not request.get("req_id"):
                logger.error(f"DP worker {dp_rank} received malformed release request")
                continue
            req_id = request["req_id"]
            task = asyncio.create_task(
                _retire_abandoned_encode(enc, encode_tasks.get(req_id), req_id)
            )
            release_tasks.add(task)
            task.add_done_callback(release_tasks.discard)

    # Acquire-before-recv → back-pressure propagates to the dispatcher
    # PUSH buffer. Must be at least max_batch_size or batching degrades.
    max_inflight = envs.SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT.get()
    if max_inflight < max_batch_size:
        logger.warning(
            f"SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT={max_inflight} is below "
            f"the effective encoder max_batch_size={max_batch_size}; the encoder "
            f"will never assemble a full batch."
        )
    inflight_sem = asyncio.Semaphore(max_inflight)
    sched.start()
    release_listener_task = asyncio.create_task(listen_for_releases())
    logger.info(f"DP worker {dp_rank} ready")

    try:
        while True:
            await inflight_sem.acquire()
            spawned = False
            try:
                try:
                    request = await async_sock_recv(recv_sock)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.error(f"DP worker {dp_rank} recv error", exc_info=True)
                    continue
                if not isinstance(request, dict):
                    logger.error(
                        f"DP worker {dp_rank} received non-dict request "
                        f"({type(request).__name__}); dropping"
                    )
                    continue
                dp_type = request.pop("_dp_type", "encode")

                async def _run(req=request, t=dp_type):
                    try:
                        await _dp_worker_handle_request(
                            enc, sched, send_sock, send_lock, dp_rank, req, t
                        )
                    finally:
                        inflight_sem.release()

                task = asyncio.create_task(_run())
                spawned = True
                inflight.add(task)
                task.add_done_callback(inflight.discard)
                if dp_type == "encode":
                    req_id = request["req_id"]
                    encode_tasks[req_id] = task

                    def forget_encode_task(
                        completed_task: asyncio.Task, request_id: str = req_id
                    ) -> None:
                        if encode_tasks.get(request_id) is completed_task:
                            encode_tasks.pop(request_id, None)
                        enc.clear_abandoned_request(request_id)

                    task.add_done_callback(forget_encode_task)
            finally:
                if not spawned:
                    inflight_sem.release()
    finally:
        release_listener_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await release_listener_task
        for task in inflight:
            task.cancel()
        for task in release_tasks:
            task.cancel()
        await asyncio.gather(*inflight, *release_tasks, return_exceptions=True)
        ctx.destroy(linger=0)


def launch_dp_worker(
    server_args: ServerArgs,
    dp_rank: int,
    gpu_id: int,
    dispatch_path: str,
    release_path: str,
    result_path: str,
):
    publish(server_args, role="encoder")
    try:
        configure_logger(server_args, prefix=f" encode_dp_worker[{dp_rank}]")
        asyncio.run(
            run_dp_worker(
                server_args,
                dp_rank,
                gpu_id,
                dispatch_path,
                release_path,
                result_path,
            )
        )
    except KeyboardInterrupt:
        logger.info(f"DP worker {dp_rank} exiting")
    except Exception:
        traceback.print_exc()


def launch_local_runtime(server_args: ServerArgs) -> EncoderRuntime:
    """Launch the current non-DP Scheduler and TP Encoder group.

    This function owns backend construction only.  HTTP/gRPC middleware,
    service registration, and network serving remain Transport concerns.
    """
    if get_parallel().num_dp_ranks > 1:
        raise ValueError(
            "launch_local_runtime requires a single DP rank; got "
            f"num_dp_ranks={get_parallel().num_dp_ranks}."
        )

    # Set up prometheus metrics.
    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()
        labels = {
            "model_name": get_serving().served_model_name,
            "dp_rank": "0",
        }
        if get_observability().extra_metric_labels:
            labels.update(get_observability().extra_metric_labels)
        server_module.encoder_metrics_collector = EncoderMetricsCollector(labels)

    process_context = mp.get_context("spawn")
    zmq_context = zmq.Context(10)
    ipc_path_prefix = random_uuid()
    port_args = PortArgs.init_new(server_args)
    if get_parallel().dist_init_addr:
        dist_init_method = NetworkAddress.parse(get_parallel().dist_init_addr).to_tcp()
    else:
        dist_init_method = NetworkAddress(
            get_serving().host or "127.0.0.1", port_args.nccl_port
        ).to_tcp()

    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        trace_set_thread_info("Encoder")

    send_sockets: List[zmq.Socket] = []
    tp_processes: List[mp.Process] = []
    for rank in range(1, get_parallel().tp_size):
        schedule_path = f"ipc:///tmp/{ipc_path_prefix}_schedule_{rank}"
        send_sockets.append(
            get_zmq_socket(zmq_context, zmq.PUSH, schedule_path, bind=False)
        )
        process = process_context.Process(
            target=launch_encoder,
            args=(server_args, schedule_path, dist_init_method, rank),
            daemon=True,
        )
        process.start()
        tp_processes.append(process)

    encoder = MMEncoder(server_args, dist_init_method=dist_init_method)
    max_batch_size, coalesce_same_turn = _resolve_encoder_batch_policy(
        encoder.model_type,
        ENCODER_MAX_BATCH_SIZE,
        ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    )
    scheduler = EncoderScheduler(
        encoder,
        send_sockets,
        max_batch_size=max_batch_size,
        coalesce_same_turn=coalesce_same_turn,
    )
    return EncoderRuntime(
        encoder=encoder,
        scheduler=scheduler,
        send_sockets=send_sockets,
        zmq_context=zmq_context,
        tp_processes=tp_processes,
    )


def launch_dp_runtime(server_args: ServerArgs) -> DPDispatcher:
    """Launch the protocol-neutral DP backend and return its dispatcher.

    HTTP uses this entry point today.  gRPC can reuse it later without
    importing HTTP application state or Uvicorn.
    """
    if get_parallel().dp_size <= 1 or get_parallel().tp_size != 1:
        raise ValueError(
            "Encoder DP mode requires --dp-size > 1 and --tp-size 1; got "
            f"dp_size={get_parallel().dp_size}, tp_size={get_parallel().tp_size}."
        )
    num_dp_ranks = get_parallel().num_dp_ranks
    logger.info(f"Launching encoder in DP mode: num_dp_ranks={num_dp_ranks}")

    # DP mode: workers (subprocesses) write metrics to the shared multiproc dir;
    # the main process exposes the aggregated /metrics endpoint.
    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()

    ctx = mp.get_context("spawn")
    ipc_prefix = random_uuid()
    async_zmq_ctx = zmq.asyncio.Context(num_dp_ranks + 1)

    result_path = f"ipc:///tmp/{ipc_prefix}_dp_result"
    result_socket = get_zmq_socket(async_zmq_ctx, zmq.PULL, result_path, True)
    dispatch_sockets: List[zmq.asyncio.Socket] = [
        get_zmq_socket(
            async_zmq_ctx, zmq.PUSH, f"ipc:///tmp/{ipc_prefix}_dp_dispatch_{r}", True
        )
        for r in range(num_dp_ranks)
    ]
    release_sockets: List[zmq.asyncio.Socket] = [
        get_zmq_socket(
            async_zmq_ctx, zmq.PUSH, f"ipc:///tmp/{ipc_prefix}_dp_release_{r}", True
        )
        for r in range(num_dp_ranks)
    ]

    worker_processes: List[mp.Process] = []

    def _kill_workers():
        for process in worker_processes:
            if process.is_alive():
                process.kill()
        for process in worker_processes:
            process.join(timeout=5)

    # Register atexit BEFORE spawn loop so partial spawns get reaped on
    # exception (atexit holds the list ref and reads it at exit time).
    atexit.register(_kill_workers)

    for dp_rank in range(num_dp_ranks):
        gpu_id = get_device().base_gpu_id + dp_rank
        # Pin the device parent-side around spawn (same convention as the
        # scheduler launcher and DP controller) so the child inherits
        # CUDA_VISIBLE_DEVICES from its first instruction, before any import
        # can enumerate CUDA. No-op unless SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS
        # is set, in which case gpu_id is reindexed to 0 and CVD is pinned.
        with maybe_reindex_device_id(gpu_id) as gpu_id:
            process = ctx.Process(
                target=launch_dp_worker,
                args=(
                    server_args,
                    dp_rank,
                    gpu_id,
                    f"ipc:///tmp/{ipc_prefix}_dp_dispatch_{dp_rank}",
                    f"ipc:///tmp/{ipc_prefix}_dp_release_{dp_rank}",
                    result_path,
                ),
                daemon=False,
            )
            process.start()
        worker_processes.append(process)

    labels = {"model_name": get_serving().served_model_name}
    if get_observability().extra_metric_labels:
        labels.update(get_observability().extra_metric_labels)
    return DPDispatcher(
        num_dp_ranks,
        dispatch_sockets,
        release_sockets,
        result_socket,
        worker_processes,
        enable_metrics=get_observability().enable_metrics,
        labels=labels,
    )
