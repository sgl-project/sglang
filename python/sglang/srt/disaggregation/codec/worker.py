"""Codec export worker: the P-side conversion pipeline on the page pool.

One message = one chunk x component x target rank, carried by ONE granted
page of the component's HostDramPagePool (page size = that component's chunk
payload, e.g. the 44 MiB MLA unit). Envelopes are packed sequentially inside
the page: each frame reserves a span behind a 64B PDW2 header, the backend
converts into the reserved payload area, and the header is written in place.
The message is then handed to the sink together with the page's Grant, which
already has the (src_addrs, lengths) shape Mooncake's
batch_transfer_sync_write expects; the sink fills the matching D-side
addresses from the receiver grant, sends, and releases the page.

Packing follows the chunk (plan per ChunkJob, no cross-chunk message) and the
component (never mixing components).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Optional

import msgspec

from sglang.srt.disaggregation.codec.adapters.base import FramePlan, MessagePlan
from sglang.srt.disaggregation.codec.page_pool import CodecPagePools, PageMessage
from sglang.srt.disaggregation.codec.spi import CodecBackend, CodecHandle

logger = logging.getLogger(__name__)


# A sink receives one message (its page) plus the exporter's pool, so it can
# release the page after the transport completes. The sink must never copy;
# it fills the D grant addresses and sends the page's used bytes.
Sink = Callable[[PageMessage], None]


def pack_chunk(frames) -> list:
    """Packing plan for ONE chunk: one pack per MessagePlan.

    The planner emits one MessagePlan per (component, target rank); the
    page-bounded split may produce several per key - every MessagePlan is
    already a self-contained pack and passes through flattened. Flat
    FramePlan lists (backup paths) still group by (component, rank).
    Computed per ChunkJob, so messages never span a chunk boundary.
    """
    groups: dict = {}
    order = []
    for frame in frames:
        key = (frame.descriptor.component, frame.dst_rank)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(frame)
    out = []
    for key in order:
        group = groups[key]
        if all(isinstance(g, MessagePlan) for g in group):
            out.extend(group)
        else:
            out.append(group)
    return out


class ChunkJob(msgspec.Struct):
    """One chunk's worth of planned frames plus the source lookup."""

    frames: tuple[FramePlan, ...]
    request_id: str = ""
    epoch: int = 0
    source_resolver: object = None   # callable(descriptor, payload_bytes) -> src
    # Request-pool slot of the source KV; the service holds the slot while
    # the job is in flight and on_done returns the hold.
    req_pool_idx: int = -1
    on_done: object = None           # callable(job, ok: bool, source_leaked: bool)
    # First token P sampled right after prefill; shipped with KV_STATUS so
    # decode can continue generation without re-sampling it.
    first_token: int = -1
    # Prompt ids, shipped with KV_STATUS alongside first_token (decode
    # hydrates its request state from them).
    prompt_ids: list = []
    # PD room and final-chunk marker; the completion callback uses them to
    # notify decode once the last chunk has actually left the wire.
    bootstrap_room: int = -1
    last_chunk: bool = False


class WorkerStats(msgspec.Struct):
    submitted_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    frames_done: int = 0
    messages_done: int = 0
    bytes_done: int = 0
    last_error: str = ""


class CodecExportWorker:
    """Single-threaded export worker with a bounded job queue.

    Page shortage does not block the pipeline: a message whose component pool
    is momentarily full is parked and retried, so another request's message
    with a free page still proceeds. A parked message fails after
    ``page_timeout_s`` (it holds no page, so failing it frees nothing).
    """

    def __init__(
        self,
        backend: CodecBackend,
        pools: CodecPagePools,
        sink: Sink,
        max_pending_jobs: int = 8,
        page_timeout_s: float = 30.0,
        handle_timeout_s: float = 120.0,
        cancel_grace_s: float = 5.0,
        page_granularity: int = 256,
        submit_timeout_s: float = 30.0,
        parked_budget: Optional[int] = None,
    ):
        self._backend = backend
        self._pools = pools
        self._sink = sink
        self._queue: queue.Queue = queue.Queue(maxsize=max_pending_jobs)
        self._page_timeout = page_timeout_s
        self._handle_timeout = handle_timeout_s
        self._cancel_grace_s = cancel_grace_s
        self._page_granularity = page_granularity
        self._submit_timeout = submit_timeout_s
        self._parked_budget = parked_budget
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._stop_deadline: Optional[float] = None
        self._lock = threading.Lock()
        self._stats = WorkerStats()
        # Messages waiting for a free page: (parked_at, job, msg). Bounded
        # by parked_budget so queue+parked together stay a bounded pending
        # set; past it the worker stops dequeuing and submit backpressures.
        self._parked: list = []
        # Per-job unresolved message count / failure marks, keyed by id(job);
        # entries are dropped when the count reaches zero.
        self._job_pending: dict = {}
        self._job_failed: set = set()
        self._job_src_leaked: set = set()
        # req_pool_idx values whose jobs must be dropped (request aborted).
        self._cancel_reqs: set = set()

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("worker already started")
        self._thread = threading.Thread(
            target=self._run, name="codec-export", daemon=True
        )
        self._thread.start()

    def stop(self, drain_timeout_s: float = 30.0) -> dict:
        """Drain and join; reports whether the thread actually exited.

        The caller must not close pools or unregister regions while the
        worker is still alive - it may still touch pool pages.
        """
        self._stop_deadline = time.monotonic() + drain_timeout_s
        self._stopping.set()
        exited = True
        if self._thread is not None:
            self._thread.join(drain_timeout_s)
            exited = not self._thread.is_alive()
            if exited:
                self._thread = None
        with self._lock:
            parked_left = len(self._parked)
            queued_left = self._queue.qsize()
        return {
            "exited": exited,
            "parked_dropped": parked_left,
            "queued_dropped": queued_left,
        }

    # ---- submit (scheduler thread) --------------------------------------
    def submit(self, job: ChunkJob, timeout: Optional[float] = None) -> bool:
        """Enqueue a chunk job. ``timeout=None`` uses the configured submit
        budget (bounded scheduler backpressure); ``timeout=0`` tries once."""
        if self._stopping.is_set():
            raise RuntimeError("worker is stopping")
        budget = self._submit_timeout if timeout is None else timeout
        deadline = time.monotonic() + budget
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    # Budget exhausted: try exactly once, never block the
                    # scheduler for a queue-slot poll interval.
                    self._queue.put_nowait(job)
                else:
                    self._queue.put(job, timeout=min(0.05, remaining))
                with self._lock:
                    self._stats.submitted_jobs += 1
                return True
            except queue.Full:
                if remaining <= 0:
                    return False
                if self._stopping.is_set():
                    return False

    def stats(self) -> WorkerStats:
        with self._lock:
            return msgspec.structs.replace(self._stats)

    def pending(self) -> int:
        return self._queue.qsize()

    # ---- cancel (request aborted by the scheduler) ------------------------
    def cancel_req(self, req_pool_idx: int) -> None:
        """Drop queued/parked work of one request; the job currently
        converting aborts at the next message boundary. Dropped work is
        settled through on_done so source holds are returned."""
        with self._lock:
            self._cancel_reqs.add(req_pool_idx)
        kept = []
        while True:
            try:
                job = self._queue.get_nowait()
            except queue.Empty:
                break
            if job.req_pool_idx == req_pool_idx:
                self._finish_job(job, error=_RequestAborted())
            else:
                kept.append(job)
        for job in kept:
            self._queue.put_nowait(job)
        with self._lock:
            parked, self._parked = self._parked, []
        survivors = []
        for entry in parked:
            if entry[1].req_pool_idx == req_pool_idx:
                self._finish_message(entry[1], ok=False, error=_RequestAborted())
            else:
                survivors.append(entry)
        with self._lock:
            self._parked = survivors + self._parked

    def clear_cancel(self, req_pool_idx: int) -> None:
        """Forget the cancel mark once the request's hold reached zero; the
        slot may then be reused by a new request."""
        with self._lock:
            self._cancel_reqs.discard(req_pool_idx)

    def _is_cancelled(self, job: ChunkJob) -> bool:
        with self._lock:
            return job.req_pool_idx in self._cancel_reqs

    # ---- worker thread ---------------------------------------------------
    def _parked_full(self) -> bool:
        if self._parked_budget is None:
            # Parking more packs than the pools have pages can never
            # progress; cap there by default.
            self._parked_budget = max(
                1, sum(self._pools.page_count(c)
                       for c in self._pools.components())
            )
        return len(self._parked) >= self._parked_budget

    def _run(self) -> None:
        while True:
            self._retry_parked()
            if self._stopping.is_set():
                past_deadline = (
                    self._stop_deadline is not None
                    and time.monotonic() > self._stop_deadline
                )
                if not self._parked and (self._queue.empty() or past_deadline):
                    return
            if self._parked_full():
                # Starved packs already exceed the budget: do not dequeue
                # more work, or the parked set would grow unbounded while
                # submit() still sees a draining queue.
                time.sleep(0.01)
                continue
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._process(job)
            except Exception as exc:  # noqa: BLE001 - recorded, job aborted
                self._finish_job(job, error=exc)

    def _retry_parked(self) -> None:
        """Progress parked messages whose page arrived; fail the ones that
        waited past page_timeout (they hold no page, so nothing leaks)."""
        if not self._parked:
            return
        force_fail = (
            self._stopping.is_set()
            and self._stop_deadline is not None
            and time.monotonic() > self._stop_deadline
        )
        still = []
        for parked_at, job, msg in self._parked:
            if self._is_cancelled(job):
                self._finish_message(job, ok=False, error=_RequestAborted())
                continue
            timed_out = time.monotonic() - parked_at > self._page_timeout
            if timed_out or force_fail:
                self._finish_message(
                    job, ok=False,
                    error=TimeoutError(
                        f"no free page for {msg.descriptor.component!r} "
                        f"within {self._page_timeout}s"
                    ),
                )
                continue
            message = self._pools.acquire(msg.descriptor.component, timeout=0.0)
            if message is None:
                still.append((parked_at, job, msg))
                continue
            self._fill_and_send(job, msg, message)
        self._parked = still

    def _process(self, job: ChunkJob) -> None:
        # The planner already emits one MessagePlan per (component, target
        # rank, chunk); each is a single envelope. pack_chunk is kept for
        # grouping flat FramePlans (backup paths) but is a pass-through here.
        msgs = pack_chunk(job.frames)
        with self._lock:
            self._job_pending[id(job)] = len(msgs)
        for msg in msgs:
            if self._is_cancelled(job):
                self._finish_message(job, ok=False, error=_RequestAborted())
                continue
            message = self._pools.acquire(msg.descriptor.component, timeout=0.0)
            if message is None:
                self._parked.append((time.monotonic(), job, msg))
                continue
            self._fill_and_send(job, msg, message)

    def _finish_message(self, job: ChunkJob, ok: bool, error=None,
                        src_leaked: bool = False) -> None:
        """Per-message completion; a job is done when its count hits zero."""
        with self._lock:
            if not ok:
                self._job_failed.add(id(job))
                self._stats.last_error = f"{type(error).__name__}: {error}"
            if src_leaked:
                self._job_src_leaked.add(id(job))
            remaining = self._job_pending.get(id(job))
            if remaining is None:
                return
            remaining -= 1
            if remaining > 0:
                self._job_pending[id(job)] = remaining
                return
            self._job_pending.pop(id(job), None)
            failed = id(job) in self._job_failed
            self._job_failed.discard(id(job))
            leaked = id(job) in self._job_src_leaked
            self._job_src_leaked.discard(id(job))
            if failed:
                self._stats.failed_jobs += 1
            else:
                self._stats.completed_jobs += 1
        self._notify_done(job, ok=not failed, source_leaked=leaked)

    def _notify_done(self, job: ChunkJob, ok: bool,
                     source_leaked: bool = False) -> None:
        """Return the job's source hold to the service; called exactly once
        per job, after the backend is confirmed to no longer read the
        source (or with source_leaked when it cannot be confirmed)."""
        if job.on_done is not None:
            try:
                job.on_done(job, ok, source_leaked)
            except Exception:  # noqa: BLE001 - a hold callback must not kill the worker
                logger.exception("on_done callback failed for rid=%s",
                                 job.request_id)

    def _finish_job(self, job: ChunkJob, error=None) -> None:
        """Account a job whose planning itself failed (no message ran)."""
        with self._lock:
            self._stats.failed_jobs += 1
            self._stats.last_error = f"{type(error).__name__}: {error}"
        self._notify_done(job, ok=False)

    def _fill_and_send(self, job: ChunkJob, msg: MessagePlan, message) -> None:
        try:
            self._convert_pack_send(job, msg, message)
        except Exception as exc:  # noqa: BLE001 - page already handled below
            logger.warning(
                "codec export failed: rid=%s %s: %s",
                job.request_id, type(exc).__name__, exc,
            )
            self._finish_message(
                job, ok=False, error=exc,
                src_leaked=isinstance(exc, _SourceReadUnconfirmed),
            )
            return
        self._finish_message(job, ok=True)
        with self._lock:
            self._stats.messages_done += 1

    def _convert_pack_send(self, job: ChunkJob, msg: MessagePlan, message) -> None:
        """One envelope = the whole message: reserve the payload once,
        convert per layer into contiguous slices, pack ONE header."""
        handed_off = False
        try:
            payload_off, payload_view = message.reserve_payload(msg.payload_bytes)
            for frame, offset in zip(msg.frames, msg.offsets):
                src = job.source_resolver(frame.descriptor, frame.payload_bytes)
                spec = _Spec(frame.payload_bytes, self._page_granularity)
                plan = self._backend.plan_export(spec, frame.descriptor, None)
                if plan.payload_bytes_upper != frame.payload_bytes:
                    raise ValueError(
                        f"plan_export upper {plan.payload_bytes_upper} != frame "
                        f"{frame.payload_bytes} (layer={frame.descriptor.layer_id})"
                    )
                handle = self._backend.export_async(
                    src, plan, payload_view[offset:offset + frame.payload_bytes], None
                )
                if not isinstance(handle, CodecHandle):
                    raise TypeError(f"export_async returned {type(handle).__name__}")
                if not handle.wait(self._handle_timeout):
                    self._backend.cancel(handle)
                    if handle.wait(self._cancel_grace_s):
                        # backend confirmed it stopped writing (error or not):
                        # the page buffer is safe to reuse even though the
                        # payload is garbage.
                        raise _CancelConfirmed(
                            f"export timed out after {self._handle_timeout}s"
                        )
                    raise _SourceReadUnconfirmed(
                        f"export timed out and backend did not confirm stop "
                        f"within {self._cancel_grace_s}s (page quarantined)"
                    )
                if handle.error() is not None:
                    raise RuntimeError(f"export failed: {handle.error()}")
                actual = handle.payload_bytes
                if actual != frame.payload_bytes:
                    raise ValueError(
                        f"backend produced {actual} bytes, plan says "
                        f"{frame.payload_bytes}"
                    )
            message.pack_header(payload_off, msg.descriptor, msg.payload_bytes,
                                msg.flags)
            # CRC32C carried in the PDW2 header (FLAG_PAYLOAD_CRC); decode
            # verifies it over the payload bytes it receives.
            logger.info(
                "codec checksum: room=%s rid=%s comp=%s bytes=%d "
                "payload_crc32c=%08x",
                job.bootstrap_room, job.request_id,
                getattr(msg.descriptor.component, "name",
                        msg.descriptor.component),
                msg.payload_bytes, message.payload_crc32c,
            )
            # Route/ownership identity for the sink's per-request grant and
            # for the completion credential. dst_rank picks the rank-scoped
            # grant queue when the decode spans dst_tp > 1.
            message.request_id = job.request_id
            message.epoch = job.epoch
            # Routing rank, not the wire field: replicated components carry
            # 0xFF in the header yet still belong to one target rank.
            message.dst_rank = (
                msg.dst_rank if msg.dst_rank >= 0 else msg.descriptor.dst_rank
            )
            message.wire_seq = msg.descriptor.seq
            handed_off = True
            self._sink(message)   # sink sends the page and releases it
            with self._lock:
                self._stats.frames_done += len(msg.frames)
                self._stats.bytes_done += message.used_bytes
        except _CancelConfirmed:
            # Backend confirmed it stopped writing: the buffer is reusable even
            # though the payload is garbage - release it, don't quarantine.
            self._pools.release(message)
            raise
        except Exception:
            # Any other failure (incl. timeout without stop confirmation): the
            # backend may still be writing, so the page stays quarantined.
            if not handed_off:
                self._pools.discard(message)
            raise


class _Spec:
    """Minimal source spec handed to plan_export on the worker path."""

    __slots__ = ("bytes", "page_granularity")

    def __init__(self, nbytes: int, page_granularity: int = 256):
        self.bytes = nbytes
        self.page_granularity = page_granularity


class _CancelConfirmed(RuntimeError):
    """The backend confirmed it stopped writing after our cancel request."""


class _RequestAborted(RuntimeError):
    """The request was aborted; the work was dropped, not failed."""


class _SourceReadUnconfirmed(TimeoutError):
    """Cancel was not confirmed: the backend may still be reading the
    source KV pages, so the job's source hold must not be returned."""
