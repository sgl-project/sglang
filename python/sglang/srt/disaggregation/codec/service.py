"""Service wiring: codec session + export worker inside the P scheduler.

Owns one CodecSession and one CodecExportWorker per P worker (rank), created
once the model text config and the serving KV pool are available, and exposes
``submit_chunk`` for the ``send_kv_chunk`` hook: the native prefill path
submits a ChunkJob per chunk; the worker converts (colleague's kernels), packs
envelopes into the wire page pool, and hands each message to the sink (the
Mooncake send).

This is the P-side counterpart of the D-side import adapter; only P wiring
lives here.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Optional

import msgspec

from sglang.srt.disaggregation.codec.control import (
    NativeControlPlane,
    grants_with_wait,
)
from sglang.srt.disaggregation.codec.session import CodecSession, CodecSessionConfig
from sglang.srt.disaggregation.codec.kv_source import NativeKVSource
from sglang.srt.disaggregation.codec.worker import ChunkJob, CodecExportWorker

logger = logging.getLogger(__name__)


class _Submission(msgspec.Struct):
    """One chunk waiting for grants before it reaches the export worker."""

    job: ChunkJob
    room: int
    packs_by_rank: dict
    req_pool_idx: int
    timeout: Optional[float] = None


class CodecService:
    """P-side codec session + export worker, held by the scheduler."""

    def __init__(
        self, session: CodecSession, source: NativeKVSource,
        grant_timeout_s: float = 30.0,
    ):
        self.session = session
        self.source = source
        self._worker: Optional[CodecExportWorker] = None
        self._sink = None
        self._completion_cb = None
        # Grant fetching (METADATA RTT) runs on its own thread, never on the
        # scheduler: a transient slot shortage is waited out there instead of
        # stalling prefill. See grants_with_wait.
        self._grant_timeout_s = grant_timeout_s
        self._submit_queue: queue.Queue = queue.Queue(maxsize=32)
        self._submit_thread: Optional[threading.Thread] = None
        self._submit_thread_lock = threading.Lock()
        self._submit_stopping = threading.Event()
        self._cancelled_reqs: set = set()
        # Source-KV holds: req_pool_idx -> unfinished chunk count. A chunk
        # is held from submit until the worker confirms the backend no
        # longer reads the source pages; the scheduler's release path must
        # not free the slot before then, or a reused slot would feed
        # another request's data into the conversion.
        self._src_holds: dict = {}
        self._src_leaks: dict = {}
        self._holds_lock = threading.Lock()
        self._holds_empty = threading.Condition(self._holds_lock)
        # Wire frame seq: the receiver's frame identity (staging slot =
        # seq mod ring_slots), so it must be unique across every frame the
        # process sends -- D's credit ring is keyed by (comp, ring) with
        # seq as the slot selector, so a per-request counter that restarts
        # at 0 would collide with another concurrent room's seq
        # (SEQ_OWNED_BY_OTHER_REQUEST / SLOT_IN_USE). One global counter
        # for all requests; the per-request table tracks the last seq per
        # rid so retries of the same chunk reuse the same window.
        self._seq_next: int = 0
        self._seq_lock = threading.Lock()
        self._seq_counters: dict[str, int] = {}
        # Control plane (grants + completion): Native (stock bootstrap), set
        # by start() once the scheduler wires its callback.
        self.control = None

    @classmethod
    def create(
        cls,
        session_config: CodecSessionConfig,
        text_config,
        pool,
        req_to_token,
        page_size: int,
        *,
        mamba_index_map=None,
        mamba_translate=None,
    ) -> "CodecService":
        session = CodecSession.create(session_config, text_config)
        source = NativeKVSource(
            pool,
            req_to_token,
            page_size,
            mamba_index_map=mamba_index_map,
            mamba_translate=mamba_translate,
            src_tp=session_config.src_tp,
            dst_tp=session_config.dst_tp,
        )
        return cls(session, source)

    @property
    def pools(self):
        return self.session.pools

    def clear_request(self, request_id: str) -> None:
        """sender.clear(): forget per-request sequence bookkeeping. The
        global seq counter is never rewound: seq is unique process-wide."""
        self._seq_counters.pop(request_id, None)

    def start(self, sink) -> None:
        if self._worker is not None:
            return
        self._sink = sink
        self._worker = self.session.start_worker(sink)
        self._ensure_submit_thread()

    def set_completion_callback(self, callback) -> None:
        """Called with the ChunkJob after a final chunk leaves the wire."""
        self._completion_cb = callback
        self.control = NativeControlPlane(lambda: self._sink, callback)

    def stop(self, timeout_s: float = 30.0) -> dict:
        """Stop in resource-dependency order: worker (conversion) -> sink
        (DMA in flight) -> pools (mappings). A step that cannot confirm
        completion stops the sequence: later steps would release memory the
        earlier one still uses, so they are left for a retry and the report
        says what was kept open."""
        report = {
            "errors": [], "submit": None, "worker": None, "sink": None,
            "pools": None,
        }
        report["submit"] = self._stop_submit_thread(timeout_s)
        if not report["submit"]:
            report["errors"].append(
                "submit thread still running after timeout; worker and sink "
                "left open"
            )
            return report
        if self._worker is not None:
            report["worker"] = self._worker.stop(timeout_s)
            if not report["worker"]["exited"]:
                report["errors"].append(
                    "worker still running after timeout; sink and pools left open"
                )
                return report
            self._worker = None
        if self._sink is not None and hasattr(self._sink, "close"):
            try:
                report["sink"] = self._sink.close(timeout_s)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(
                    f"sink close failed: {exc}; pools left open"
                )
                return report
            if report["sink"] and report["sink"].get("kept_registered"):
                # Regions still registered (transfers in flight or an
                # unregister failure): the pools' mappings must stay valid
                # under them, so closing them now is unsafe. The caller
                # keeps the service and retries stop() later.
                report["errors"].append(
                    "regions still registered; pools left open for retry"
                )
                return report
        report["pools"] = self.session.stop(timeout_s)
        return report

    def submit_chunk(
        self,
        *,
        request_id: str,
        chunk_start: int,
        chunk_end: int,
        last_chunk: bool,
        req_pool_idx: int,
        epoch: int = 1,
        src_rank: int = 0,
        room: int = 0,
        first_token: int = -1,
        prompt_ids: list = [],
        timeout=None,
        on_planned=None,
        dst_rank_filter: Optional[int] = None,
    ) -> bool:
        """Submit one chunk at the native send_kv_chunk boundary.

        ``src_rank`` is this P worker's TP rank; the planner maps it to the
        D ranks this rank serves (src_rank * dst_tp/src_tp ..), so with
        P4->D8 each P rank plans to its own pair of D ranks. ``room`` is
        the numeric request identity the wire header carries (the bootstrap
        room); ``request_id`` stays the scheduler's routing string.
        """
        if self._worker is None:
            raise RuntimeError("codec service not started")
        frames = self.session.plan_chunk(
            chunk_start, chunk_end, last_chunk=last_chunk, epoch=epoch,
            src_rank=src_rank,
        )
        # Page-bounded split: a message bigger than one page becomes
        # several packs here, each sent and released on its own.
        frames = self.session.pack_chunk(frames)
        if dst_rank_filter is not None:
            # Smoke against a subset of decode ranks (e.g. rank0 service only):
            # drop packs routed to ranks that have no session, so they cannot
            # fall back to the sink's default address. Seq must start at 0
            # continuously for the kept ranks.
            frames = tuple(
                m for m in frames
                if (m.dst_rank if m.dst_rank >= 0 else m.descriptor.dst_rank)
                == dst_rank_filter
            )
        # Stamp the wire identity after the split so every pack has its own
        # seq (the slot selector) and the request's numeric room. seq comes
        # from the process-global counter: concurrent rooms must never share
        # a seq, or D's credit ring maps two rooms onto the same slot.
        with self._seq_lock:
            seq_base = self._seq_next
            self._seq_next += len(frames)
        for i, msg in enumerate(frames):
            msg.descriptor.seq = (seq_base + i) & 0xFFFFFFFF
            msg.descriptor.request_id = int(room) & 0xFFFFFFFF
        self._seq_counters[request_id] = seq_base
        dump_dir = os.environ.get("SGLANG_PD_CODEC_DUMP_DIR")
        if dump_dir:
            import json as _json
            os.makedirs(dump_dir, exist_ok=True)
            meta = {
                "request_id": request_id,
                "room": int(room),
                "prompt_ids": [int(t) for t in prompt_ids],
                "first_token": int(first_token),
                "chunk_start": int(chunk_start),
                "chunk_end": int(chunk_end),
                "last_chunk": bool(last_chunk),
                "packs": len(frames),
            }
            with open(os.path.join(dump_dir, f"request_{int(room)}.json"),
                      "w") as f:
                _json.dump(meta, f, indent=2, sort_keys=True)
        packs_by_rank: dict[int, list] = {}
        for msg in frames:
            # Group by routing rank; descriptor.dst_rank is the wire value
            # (0xFF for replicated) and must not key the grants.
            rank = msg.dst_rank if msg.dst_rank >= 0 else msg.descriptor.dst_rank
            packs_by_rank.setdefault(int(rank), []).append(msg)
        logger.info(
            "codec chunk submit: rid=%s room=%d range=[%d,%d) packs=%d "
            "seq=[%d,%d)",
            request_id, room, chunk_start, chunk_end, len(frames),
            seq_base, seq_base + len(frames),
        )
        if on_planned is not None:
            try:
                proceed = on_planned(packs_by_rank)
            except Exception:  # noqa: BLE001 - accounting must not drop a chunk
                logger.exception("codec on_planned callback failed")
                proceed = False
            if proceed is False:
                # The caller could not place this chunk (e.g. no staging
                # grants): do not enqueue it into the worker.
                return False
        job = ChunkJob(
            frames=frames,
            request_id=request_id,
            epoch=epoch,
            source_resolver=lambda desc, n: self.source.resolve(
                req_pool_idx, desc, n, seq_len=chunk_end),
            req_pool_idx=req_pool_idx,
            on_done=self._on_job_done,
            bootstrap_room=room,
            last_chunk=last_chunk,
            first_token=first_token,
            prompt_ids=prompt_ids,
        )
        with self._holds_lock:
            self._src_holds[req_pool_idx] = self._src_holds.get(req_pool_idx, 0) + 1
        if self._submit_stopping.is_set():
            with self._holds_lock:
                self._return_hold(req_pool_idx)
            return False
        self._ensure_submit_thread()
        try:
            self._submit_queue.put_nowait(
                _Submission(job=job, room=room, packs_by_rank=packs_by_rank,
                            req_pool_idx=req_pool_idx, timeout=timeout))
        except queue.Full:
            with self._holds_lock:
                self._return_hold(req_pool_idx)
            logger.warning_once(
                "codec submit queue full (rid=%s room=%d) -- lower the "
                "concurrent chunk count or check the export worker "
                "consumption rate",
                request_id, room,
            )
            return False
        return True

    # ---- submit stage (grants off the scheduler thread) --------------------
    def _ensure_submit_thread(self) -> None:
        with self._submit_thread_lock:
            if self._submit_thread is not None:
                return
            self._submit_thread = threading.Thread(
                target=self._submit_loop, name="codec-submit", daemon=True)
            self._submit_thread.start()

    def _submit_loop(self) -> None:
        while True:
            try:
                sub = self._submit_queue.get(timeout=0.2)
            except queue.Empty:
                if self._submit_stopping.is_set():
                    return
                continue
            try:
                self._process_submission(sub)
            except Exception:  # noqa: BLE001 - one bad chunk must not kill it
                logger.exception("codec submission failed")
            if self._submit_stopping.is_set() and self._submit_queue.empty():
                return

    def _process_submission(self, sub: _Submission) -> None:
        job = sub.job
        if self._submit_stopping.is_set() or self._is_cancelled(sub.req_pool_idx):
            with self._holds_lock:
                self._return_hold(sub.req_pool_idx)
            return
        if self.control is not None:
            ok = grants_with_wait(
                self.control, sub.room, job.request_id, sub.packs_by_rank,
                timeout_s=self._grant_timeout_s,
                should_abort=lambda: (
                    self._submit_stopping.is_set()
                    or self._is_cancelled(sub.req_pool_idx)),
            )
            if not ok:
                self._on_job_done(job, False, False)
                return
        try:
            ok = self._worker.submit(job, timeout=sub.timeout)
        except Exception:  # noqa: BLE001 - fail the room, keep the thread
            logger.exception("codec worker submit failed rid=%s", job.request_id)
            self._on_job_done(job, False, False)
            return
        if not ok:
            logger.warning_once(
                "codec worker queue full (rid=%s) -- lower the concurrent "
                "chunk count or check the export worker consumption rate",
                job.request_id,
            )
            self._on_job_done(job, False, False)

    def _stop_submit_thread(self, timeout_s: float) -> bool:
        self._submit_stopping.set()
        thread = self._submit_thread
        if thread is None:
            return True
        thread.join(timeout_s)
        if thread.is_alive():
            # It may still hand a job to the worker; leave worker/sink/pools
            # alone (the caller reports and retries stop later).
            return False
        self._submit_thread = None
        # Anything that never reached the worker: return its source hold.
        while True:
            try:
                sub = self._submit_queue.get_nowait()
            except queue.Empty:
                break
            with self._holds_lock:
                self._return_hold(sub.req_pool_idx)
        return True

    def _is_cancelled(self, req_pool_idx: int) -> bool:
        with self._holds_lock:
            return req_pool_idx in self._cancelled_reqs

    # ---- source-KV holds ---------------------------------------------------
    def src_held(self, req_pool_idx: int) -> bool:
        """True while a submitted chunk may still read this slot's KV; the
        scheduler must not release the slot (or reuse it) until clear. A
        leaked hold (backend stop unconfirmed) stays held forever - the
        conservative twin of the quarantined output page."""
        with self._holds_lock:
            return (self._src_holds.get(req_pool_idx, 0) > 0
                    or req_pool_idx in self._src_leaks)

    def _return_hold(self, req_pool_idx: int) -> None:
        # Caller holds _holds_lock.
        left = self._src_holds.get(req_pool_idx, 0) - 1
        if left > 0:
            self._src_holds[req_pool_idx] = left
            return
        self._src_holds.pop(req_pool_idx, None)
        # Slot may be reused after this: drop the cancel marks.
        self._cancelled_reqs.discard(req_pool_idx)
        if self._worker is not None:
            self._worker.clear_cancel(req_pool_idx)
        self._holds_empty.notify_all()

    def _on_job_done(self, job, ok: bool, source_leaked: bool) -> None:
        with self._holds_lock:
            if source_leaked:
                # Cancel was not confirmed: the backend may still read the
                # source. Keep the slot out of circulation permanently and
                # report, like the quarantined output page.
                self._src_leaks[job.req_pool_idx] = (
                    self._src_leaks.get(job.req_pool_idx, 0) + 1
                )
                logger.error(
                    "codec: source hold LEAKED for rid=%s req_pool_idx=%s "
                    "(backend stop unconfirmed); slot stays out of "
                    "circulation",
                    job.request_id, job.req_pool_idx,
                )
            self._return_hold(job.req_pool_idx)
        if job.last_chunk and self.control is not None:
            self.control.complete(job, ok)

    def cancel_request(self, req_pool_idx: int, timeout_s: float = 5.0) -> dict:
        """Abort path: drop the request's queued/parked conversions and wait
        (bounded) for the running one to hit a message boundary. Returns
        {"cleared": bool, "leaked": int}; on timeout the caller may still
        free the slot - a small residual race we accept on the abort path.
        """
        with self._holds_lock:
            self._cancelled_reqs.add(req_pool_idx)
        if self._worker is not None:
            self._worker.cancel_req(req_pool_idx)
        deadline = time.monotonic() + timeout_s
        with self._holds_lock:
            while self._src_holds.get(req_pool_idx, 0) > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._holds_empty.wait(timeout=min(remaining, 0.05))
            cleared = self._src_holds.get(req_pool_idx, 0) == 0
            leaked = self._src_leaks.get(req_pool_idx, 0)
        return {"cleared": cleared, "leaked": leaked}

    def stats(self):
        return self._worker.stats() if self._worker is not None else None
