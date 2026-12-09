"""
Staging handler for heterogeneous TP KV cache transfer.

Isolates staging scatter lifecycle from decode.py and conn.py.
Generic (backend-agnostic) code is at the top; mooncake-specific
protocol code is at the bottom.
"""

from __future__ import annotations

import dataclasses

from sglang.srt.disaggregation.common import xfer2_trace as X2
import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.messages import (
    StagingReq,
    StagingRsp,
    Watermark,
)
from sglang.srt.runtime_context import (
    get_schedule,
)
from sglang.srt.utils import (
    create_device_event,
    create_device_stream,
    device_stream_context,
)

logger = logging.getLogger(__name__)

STAGING_COPY_BUFFERS_ALIGNED_16_KEY = "staging_copy_buffers_aligned_16"

# Bounded wait for a watermark advance before re-enqueueing a deferred staging
# chunk, so the re-enqueue retry does not busy-spin a core.
STAGING_WATERMARK_WAIT_S = 0.001

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest


# ======================================================================
# Generic staging state and handler (backend-agnostic)
# ======================================================================


@dataclasses.dataclass
class DecodeStagingContext:
    """Staging-specific context for decode mode."""

    allocator: object = None
    room_bootstrap: dict = dataclasses.field(default_factory=dict)
    room_receivers: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class PrefillStagingContext:
    """Staging-specific context for prefill mode."""

    buffers: list = dataclasses.field(default_factory=list)
    remote_watermarks: dict = dataclasses.field(default_factory=dict)
    watermark_cv: threading.Condition = dataclasses.field(
        default_factory=threading.Condition
    )
    # (room, chunk_idx, session_id) keys for chunks already requested.
    prefetch_requested: set = dataclasses.field(default_factory=set)
    # Rooms that have already had their full prefetch fan-out triggered. Used
    # to short-circuit per-room prefetch entry on every chunk after the first.
    prefetched_rooms: set = dataclasses.field(default_factory=set)
    prefetch_sockets: dict = dataclasses.field(default_factory=dict)


def build_staging_kv_buffer_info(
    k_buffers: list,
    v_buffers: list,
    page_size: int,
    slot_layer_ids: Optional[List[int]] = None,
) -> dict:
    """Store KV buffer info for staging, and check buffer alignment once here."""
    from sglang.srt.disaggregation.common.staging_buffer import (
        kv_buffers_preserve_16_byte_alignment,
    )

    k_buffers = list(k_buffers)
    v_buffers = list(v_buffers)
    buffers = k_buffers + v_buffers
    buffers_aligned_16 = False
    if buffers:
        head_dim = buffers[0].shape[-1]
        stride_pool_token = buffers[0].shape[1] * head_dim
        buffers_aligned_16 = kv_buffers_preserve_16_byte_alignment(
            buffers,
            stride_pool_token=stride_pool_token,
            head_dim=head_dim,
        )

    return {
        "k_buffers": k_buffers,
        "v_buffers": v_buffers,
        "page_size": page_size,
        "slot_layer_ids": list(slot_layer_ids or []),
        STAGING_COPY_BUFFERS_ALIGNED_16_KEY: buffers_aligned_16,
    }


class DecodeStagingHandler:
    """Decode-side staging scatter lifecycle manager.

    Scatter submission can be called from the decode_thread (background) as
    soon as all writers/ranks have arrived, while event checking and freeing
    always run on the scheduler main thread.
    """

    def __init__(
        self,
        kv_manager,
        staging_allocator,
        kv_buffer_info: dict,
        decode_tp: int,
        total_kv_heads: int,
        tp_rank: int,
        scheduler,
    ):
        self.kv_manager = kv_manager
        self.staging_allocator = staging_allocator
        self.kv_buffer_info = kv_buffer_info
        self.decode_tp = decode_tp
        self.total_kv_heads = total_kv_heads
        self.tp_rank = tp_rank
        self.scheduler = scheduler
        # Same stall->Failed semantics (and knob) as _check_waiting_timeout,
        # which is unreachable once the receiver has concluded Success.
        from sglang.srt.environ import envs

        self.completion_timeout = float(
            envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
        )
        self._room_to_decode_req: dict = {}
        # Stashed at registration: removal paths null decode_req.kv_receiver
        # before unregister runs, but release_room still needs it.
        self._room_to_receiver: dict = {}
        self._wm_subscribers: dict = {}
        # room -> chunk_idx -> [(page_start, num_pages, writer_id)] fan-in
        # arrivals; handler-owned so room teardown can purge them.
        self._writer_counts: dict = {}
        self._staging_lifecycle = threading.Condition()
        self._room_tokens: dict[int, object] = {}
        self._inflight_submits: dict[object, int] = {}
        self._claimed_chunks: set[tuple[object, int]] = set()
        self._closing_rooms: set[int] = set()
        self._defer_scatter = envs.SGLANG_PLB_SCATTER_DEFER.get()
        # Keep each queued chunk tied to its original room generation.
        self._pending_scatters: deque[tuple[object, int, int, int, int]] = deque()

        k_buffers = kv_buffer_info["k_buffers"]
        assert k_buffers, "k_buffers must not be empty"
        self.device = k_buffers[0].device
        assert self.device.index is not None, (
            f"KV buffers must be on an indexed device, got {self.device}; "
            f"scatter would otherwise default to device 0."
        )
        self.device_module = torch.get_device_module(self.device)
        self.gpu_id = self.device.index

    def register_wm_subscriber(self, receiver, session_id: str) -> None:
        """Register a prefill's bootstrap connection for watermark broadcasts."""
        if receiver is None or not receiver.bootstrap_infos:
            return
        key = tuple(str(bi) for bi in receiver.bootstrap_infos)
        if key in self._wm_subscribers:
            return

        self._wm_subscribers[key] = (receiver, session_id)
        # Watermark state is per prefill session. Send the current value so a
        # new session's first allocation cannot wait on a missed update.
        self._send_watermark(
            receiver,
            session_id,
            self.staging_allocator.get_watermark(),
        )

    def num_writers_for(self, receiver) -> int:
        """Compute all TP and PP writers expected for a staging chunk."""
        prefill_info = receiver.prefill_info
        prefill_tp = prefill_info.attn_tp_size
        if prefill_tp > self.decode_tp:
            tp_writers = prefill_tp // max(1, self.decode_tp)
        else:
            tp_writers = 1
        pp_writers = prefill_info.pp_size // self.kv_manager.pp_size
        return tp_writers * pp_writers

    @classmethod
    def create(cls, kv_manager, scheduler, tp_rank: int) -> DecodeStagingHandler:
        """Factory: create handler. Raises if staging infra is missing."""
        staging_allocator = kv_manager._staging_ctx.allocator
        if staging_allocator is None:
            raise RuntimeError(
                "Staging is enabled but kv_manager._staging_ctx.allocator is None. "
                "Check that the transfer backend correctly initializes the staging allocator."
            )
        kv_buffer_info = kv_manager.kv_buffer_tensors
        if kv_buffer_info is None:
            raise RuntimeError(
                "Staging is enabled but kv_manager.kv_buffer_tensors is None. "
                "Check that set_kv_buffer_tensors() was called during kv_manager init."
            )
        decode_tp = kv_manager.attn_tp_size

        from sglang.srt.disaggregation.common.staging_buffer import (
            resolve_total_kv_heads,
        )

        total_kv_heads = resolve_total_kv_heads(kv_manager.kv_args, decode_tp)
        if X2.ON:
            _x2_install_decode_wrappers()
        return cls(
            kv_manager=kv_manager,
            staging_allocator=staging_allocator,
            kv_buffer_info=kv_buffer_info,
            decode_tp=decode_tp,
            total_kv_heads=total_kv_heads,
            tp_rank=tp_rank,
            scheduler=scheduler,
        )

    # ------------------------------------------------------------------
    # Registration: called from main thread (DecodeTransferQueue)
    # ------------------------------------------------------------------

    def register_decode_req(self, room: int, decode_req: DecodeRequest) -> None:
        # Called once per room from move_preallocated, before send_metadata.
        X2.mark(room, "d_reg")
        decode_req._staging_all_success = False
        decode_req._staging_success_ts = 0.0
        decode_req._staging_failed = False
        decode_req._staging_scatter_done = False
        decode_req._chunk_events = []
        # Cross-stream scatters must wait for the new req_to_token row.
        decode_req._req_to_token_ready = None
        if self.device.type == "xpu" or self._defer_scatter:
            decode_req._req_to_token_ready = create_device_event(self.device)
            decode_req._req_to_token_ready.record(self.scheduler.schedule_stream)
        with self._staging_lifecycle:
            while room in self._closing_rooms:
                self._staging_lifecycle.wait()
            self._room_tokens[room] = object()
            self._room_to_decode_req[room] = decode_req
            self._room_to_receiver[room] = decode_req.kv_receiver
        # Scatter offsets shift suffix-relative page_start by the decode prefix,
        # exact only when the prefix is page-aligned. Fail just this request on a
        # mismatch instead of raising, which would kill the prefill scheduler.
        page_size = self.kv_buffer_info["page_size"]
        if decode_req.req.kv.cache_protected_len % page_size != 0:
            logger.error(
                "[STAGING] decode prefix length %s is not page-aligned "
                "(page_size=%s); failing room=%s (staging scatter offsets "
                "would be wrong).",
                decode_req.req.kv.cache_protected_len,
                page_size,
                room,
            )
            decode_req._staging_failed = True

    def unregister_decode_req(self, room: int) -> None:
        with self._staging_lifecycle:
            while room in self._closing_rooms:
                self._staging_lifecycle.wait()
            self._closing_rooms.add(room)
            token = self._room_tokens.pop(room, None)
            decode_req = self._room_to_decode_req.pop(room, None)
            receiver = self._room_to_receiver.pop(room, None)
            self._writer_counts.pop(room, None)
            self._pending_scatters = deque(
                entry for entry in self._pending_scatters if entry[1] != room
            )
            while token is not None and self._inflight_submits.get(token, 0):
                self._staging_lifecycle.wait()

        try:
            if decode_req is not None:
                self.release_room(room, decode_req, receiver)
            self.kv_manager._staging_ctx.room_receivers.pop(room, None)
            self.kv_manager._staging_ctx.room_bootstrap.pop(room, None)
        finally:
            with self._staging_lifecycle:
                self._closing_rooms.remove(room)
                self._staging_lifecycle.notify_all()

    def release_room(self, room: int, decode_req: DecodeRequest, receiver) -> None:
        """Free outstanding staging allocations of a room; no-op after a
        clean Success, releases watermark-pinning leaks on failure/abort."""
        # submit_chunk_scatter publishes its event before teardown reaches here.
        # Drain those scatters before freeing their staging and KV-pool slots.
        stream = self.staging_allocator._scatter_stream
        if stream is not None:
            stream.synchronize()
        if self._defer_scatter:
            for event, _ in decode_req._chunk_events:
                event.synchronize()
        chunk_infos = receiver.chunk_staging_infos if receiver is not None else []
        unscattered_allocs = []
        for chunk_idx, info in enumerate(chunk_infos):
            if info[0] >= 0:
                unscattered_allocs.append((chunk_idx, info[0]))
                chunk_infos[chunk_idx] = (-1, -1, 0, -1, 0)
        for chunk_idx, alloc_id in unscattered_allocs:
            logger.warning(
                "[STAGING] releasing unscattered staging allocation "
                "room=%s chunk=%s alloc_id=%s",
                room,
                chunk_idx,
                alloc_id,
            )
            self._free_and_send_watermark(alloc_id, decode_req)
        for _event, alloc_id in decode_req._chunk_events:
            self._free_and_send_watermark(alloc_id, decode_req)
        decode_req._chunk_events.clear()

    # ------------------------------------------------------------------
    # Scatter submission: called from decode_thread (background)
    # ------------------------------------------------------------------

    def flush_pending_scatters(self, stream) -> None:
        """Submit ready chunks between consecutive forwards on ``stream``."""
        while True:
            with self._staging_lifecycle:
                if not self._pending_scatters:
                    return
                room_token, room, chunk_idx, page_start, num_pages = (
                    self._pending_scatters.popleft()
                )
                if self._room_tokens.get(room) is not room_token:
                    continue
            self.submit_chunk_scatter(
                room,
                chunk_idx,
                page_start,
                num_pages,
                stream=stream,
                room_token=room_token,
            )

    def submit_chunk_scatter(
        self,
        room: int,
        chunk_idx: int,
        page_start: int,
        num_pages: int,
        stream=None,
        room_token: object | None = None,
    ) -> bool:
        """Submit a claimed chunk and publish its completion event."""
        from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

        with self._staging_lifecycle:
            decode_req = self._room_to_decode_req.get(room)
            if decode_req is None:
                logger.warning(
                    "[STAGING] submit_chunk_scatter: room=%s not registered, "
                    "chunk_idx=%s. This should not happen if register_decode_req "
                    "is called at kv_receiver.init() time.",
                    room,
                    chunk_idx,
                )
                return False
            receiver = self._room_to_receiver.get(room)
            token = self._room_tokens.get(room)
            chunk_infos = receiver.chunk_staging_infos if receiver is not None else []
            if (
                token is None
                or (room_token is not None and token is not room_token)
                or chunk_idx >= len(chunk_infos)
            ):
                return False
            alloc_id, staging_offset, _, _, _ = chunk_infos[chunk_idx]
            claim = (token, chunk_idx)
            if staging_offset < 0 or alloc_id < 0 or claim in self._claimed_chunks:
                return False
            self._claimed_chunks.add(claim)
            self._inflight_submits[token] = self._inflight_submits.get(token, 0) + 1

        try:
            ok = self._scatter_region(
                staging_offset, page_start, num_pages, decode_req, receiver, stream
            )
            if ok:
                event = create_device_event(self.device)
                event.record(
                    stream
                    if stream is not None
                    else self.staging_allocator._scatter_stream
                )
                # Append before zeroing so the completion check always sees either
                # the slot or the event.
                decode_req._chunk_events.append((event, alloc_id))
                chunk_infos[chunk_idx] = (
                    -1,
                    StagingAllocator.CHUNK_SCATTERED,
                    0,
                    -1,
                    0,
                )
            else:
                logger.warning(
                    "submit_chunk_scatter failed room=%s chunk_idx=%s tp_rank=%s",
                    room,
                    chunk_idx,
                    self.tp_rank,
                )
            return ok
        finally:
            with self._staging_lifecycle:
                self._claimed_chunks.remove(claim)
                remaining = self._inflight_submits[token] - 1
                if remaining:
                    self._inflight_submits[token] = remaining
                else:
                    del self._inflight_submits[token]
                    self._staging_lifecycle.notify_all()

    def is_staging_room(self, room: int) -> bool:
        """Check if a room is registered for staging scatter."""
        return room in self._room_to_decode_req

    def handle_chunk_arrived(
        self,
        room: int,
        chunk_idx: int,
        page_start: int,
        num_pages: int,
        writer_id: str,
    ) -> bool:
        """Fan in all writers, then submit or queue a complete chunk."""
        submit_now = False
        with self._staging_lifecycle:
            # Read from the stash, not decode_req.kv_receiver: a concurrent
            # teardown nulls the latter before unregister removes the room.
            receiver = self._room_to_receiver.get(room)
            room_token = self._room_tokens.get(room)
            if receiver is None or room_token is None:
                logger.warning(
                    "Staging chunk arrived for unregistered room=%s chunk=%d, skipping",
                    room,
                    chunk_idx,
                )
                return False
            room_counts = self._writer_counts.setdefault(room, {})
            arrivals = room_counts.setdefault(chunk_idx, [])
            arrivals.append((page_start, num_pages, writer_id))
            num_writers = self.num_writers_for(receiver)
            if len(arrivals) < num_writers:
                return False
            if self._defer_scatter:
                self._pending_scatters.append(
                    (room_token, room, chunk_idx, page_start, num_pages)
                )
            else:
                submit_now = True
            del room_counts[chunk_idx]

        if submit_now:
            _x2t = X2.now()
            self.submit_chunk_scatter(
                room,
                chunk_idx,
                page_start,
                num_pages,
                room_token=room_token,
            )
            X2.add("d.scatter_submit", X2.now() - _x2t)
        return True

    def submit_last_scatter_async(self, room: int) -> bool:
        """Record all-ranks Success. Scatter is fully arrival-driven (every
        chunk, including the last); advance_scatter completes the room once
        no allocation is still waiting for its arrival."""
        decode_req = self._room_to_decode_req.get(room)
        if decode_req is None:
            logger.warning(
                "[STAGING] submit_last_scatter_async: room=%s not registered. "
                "This should not happen if register_decode_req is called at "
                "kv_receiver.init() time.",
                room,
            )
            return False
        X2.mark(room, "d_success")
        if not decode_req._staging_all_success:
            # Set the timestamp before the flag so the deadline check never
            # reads a zero ts.
            decode_req._staging_success_ts = time.monotonic()
            decode_req._staging_all_success = True
        return True

    # ------------------------------------------------------------------
    # Event check + free: called from main thread (move_transferred)
    # ------------------------------------------------------------------

    def is_done(self, decode_req: DecodeRequest) -> bool:
        """Return True if staging scatter is complete for this request."""
        return decode_req._staging_scatter_done and not decode_req._chunk_events

    def is_failed(self, decode_req: DecodeRequest) -> bool:
        """Return True if staging completion timed out for this request."""
        return decode_req._staging_failed

    def advance_scatter(self, decode_req: DecodeRequest) -> None:
        """Poll scatter events, free completed allocations, detect completion.

        The room is done once all ranks reported Success AND every allocation
        was scattered AND every event fired; gating on outstanding allocations
        keeps it open while a CHUNK_READY is still in flight after Success.
        Rooms incomplete past the disaggregation waiting timeout are failed.
        """
        chunk_events = decode_req._chunk_events
        if chunk_events:
            for i in range(len(chunk_events) - 1, -1, -1):
                event, alloc_id = chunk_events[i]
                if event.query():
                    chunk_events.pop(i)
                    self._free_and_send_watermark(alloc_id, decode_req)

        if not decode_req._staging_all_success:
            return
        room = decode_req.req.bootstrap_room
        receiver = self._room_to_receiver.get(room)
        chunk_infos = receiver.chunk_staging_infos if receiver is not None else []
        incomplete = bool(chunk_events) or any(info[0] >= 0 for info in chunk_infos)
        if not incomplete:
            decode_req._staging_scatter_done = True
            X2.mark(room, "d_scatter_done")
            return
        elapsed = time.monotonic() - decode_req._staging_success_ts
        if elapsed > self.completion_timeout:
            logger.error(
                "[STAGING] room=%s not complete %.0fs after all-ranks Success "
                "(a scatter never arrived); failing the request.",
                room,
                elapsed,
            )
            decode_req._staging_failed = True

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _scatter_region(
        self,
        staging_offset: int,
        page_start: int,
        num_pages: int,
        decode_req: DecodeRequest,
        receiver,
        stream=None,
    ) -> bool:
        """Scatter on the supplied forward stream or the background stream."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            scatter_staging_to_kv,
        )

        k_buffers = self.kv_buffer_info["k_buffers"]
        v_buffers = self.kv_buffer_info["v_buffers"]
        page_size = self.kv_buffer_info["page_size"]
        dst_tp_rank = self.kv_manager.kv_args.engine_rank % self.decode_tp

        self.device_module.set_device(self.gpu_id)

        if stream is None:
            if self.staging_allocator._scatter_stream is None:
                self.staging_allocator._scatter_stream = create_device_stream(
                    self.device
                )
            scatter_stream = self.staging_allocator._scatter_stream
        else:
            scatter_stream = stream
        if decode_req._req_to_token_ready is not None:
            scatter_stream.wait_event(decode_req._req_to_token_ready)

        staging_view = self.staging_allocator.buffer.buffer[staging_offset:]
        if page_start < 0:
            # XFER-1: the request's TP-down state chunk, not KV pages.
            with device_stream_context(scatter_stream):
                return self.kv_manager._xfer_scatter_state(
                    staging_view, decode_req, self, self.num_writers_for(receiver)
                )

        req_pool_idx = decode_req.req.kv.req_pool_idx
        # page_start is suffix-relative (pages after the decode-side cached
        # prefix); req_to_token rows are absolute.
        prefix_tokens = decode_req.req.kv.cache_protected_len
        token_start = prefix_tokens + page_start * page_size
        token_end = token_start + num_pages * page_size
        prefill_tp = receiver.prefill_info.attn_tp_size

        with device_stream_context(scatter_stream):
            kv_indices = self.scheduler.req_to_token_pool.req_to_token[
                req_pool_idx, token_start:token_end
            ]
            if page_size > 1:
                page_idx_tensor = kv_indices[::page_size] // page_size
            else:
                page_idx_tensor = kv_indices

            scatter_staging_to_kv(
                staging_view,
                k_buffers,
                v_buffers,
                page_idx_tensor,
                page_size,
                prefill_tp,
                self.decode_tp,
                dst_tp_rank,
                self.total_kv_heads,
                buffers_aligned_16=self.kv_buffer_info.get(
                    STAGING_COPY_BUFFERS_ALIGNED_16_KEY, False
                ),
            )

        return True

    def _free_and_send_watermark(
        self, alloc_id: int, _decode_req: DecodeRequest
    ) -> None:
        """Free a staging allocation and broadcast watermark to all prefills."""
        _x2t = X2.now()
        self.staging_allocator.free(alloc_id)
        post_wm = self.staging_allocator.get_watermark()
        subs = list(self._wm_subscribers.values())
        for receiver, session_id in subs:
            self._send_watermark(receiver, session_id, post_wm)
        X2.add("d.free_wm_send", X2.now() - _x2t)
        X2.add("d.wm_msgs", 0.0, n=sum(len(r.bootstrap_infos) for r, _ in subs))

    @staticmethod
    def _send_watermark(receiver, session_id: str, watermark) -> None:
        """Send one allocator watermark to a registered prefill session."""
        wm_round, wm_tail = watermark
        frames = legacy.encode(
            Watermark(round=wm_round, tail=wm_tail, session_id=session_id)
        )
        for bootstrap_info in receiver.bootstrap_infos:
            try:
                sock, lock = receiver._connect_to_bootstrap_server(bootstrap_info)
                with lock:
                    sock.send_multipart(frames)
            except Exception:
                pass


def is_watermark_ready(
    staging_state, session_id: str, alloc_round: int, alloc_end: int
) -> bool:
    """Non-blocking check: is the staging region safe to write?"""
    if alloc_round <= 0:
        return True
    prev_round = alloc_round - 1
    wm_round, wm_tail = staging_state.remote_watermarks.get(session_id, (0, 0))
    return prev_round < wm_round or (prev_round == wm_round and alloc_end <= wm_tail)


def handle_watermark_msg(staging_ctx, watermark: Watermark) -> None:
    """Update remote watermark tracking from a WATERMARK message."""
    with staging_ctx.watermark_cv:
        prev = staging_ctx.remote_watermarks.get(watermark.session_id, (0, 0))
        if (watermark.round, watermark.tail) > prev:
            staging_ctx.remote_watermarks[watermark.session_id] = (
                watermark.round,
                watermark.tail,
            )
        staging_ctx.watermark_cv.notify_all()


def handle_staging_rsp(rsp: StagingRsp, transfer_infos: dict) -> None:
    """Update transfer info with a STAGING_RSP allocation."""
    tinfo = transfer_infos.get(rsp.room, {}).get(rsp.session_id)
    if tinfo is not None:
        if tinfo.staging is None:
            tinfo.staging = StagingTransferInfo()
        tinfo.staging.set_chunk(rsp.chunk_idx, rsp.offset, rsp.round, rsp.end)
    else:
        logger.warning(
            "STAGING_RSP RECV but tinfo=None room=%s chunk=%d session=%s",
            rsp.room,
            rsp.chunk_idx,
            rsp.session_id,
        )


# ======================================================================
# Staging data structures and protocol utilities
# ======================================================================


@dataclasses.dataclass
class StagingTransferInfo:
    """Per-chunk staging allocation info attached to a TransferInfo."""

    offsets: List[int] = dataclasses.field(default_factory=lambda: [-1])
    rounds: List[int] = dataclasses.field(default_factory=lambda: [0])
    ends: List[int] = dataclasses.field(default_factory=lambda: [-1])

    def set_chunk(self, idx: int, offset: int, rnd: int, end: int):
        while len(self.offsets) <= idx:
            self.offsets.append(-1)
            self.rounds.append(0)
            self.ends.append(-1)
        self.offsets[idx] = offset
        self.rounds[idx] = rnd
        self.ends[idx] = end


@dataclasses.dataclass
class StagingRegisterInfo:
    """Staging buffer registration info attached to a KVArgsRegisterInfo."""

    base_ptr: int = 0
    total_size: int = 0
    # Staging slots stay [all K, all V] after draft buffers alter kv_data_ptrs order;
    # older peers leave this empty and callers fall back to kv_layer_ids.
    slot_layer_ids: List[int] = dataclasses.field(default_factory=list)


class PrefillStagingStrategy:
    """Prefill-side staging transfer: readiness check + gather-RDMA execution.

    Encapsulates the decision logic (chunk index calculation, staging offset
    lookup, watermark readiness) and delegates actual RDMA to the kv_manager.
    """

    def __init__(self, kv_manager, staging_buffer):
        from sglang.srt.disaggregation.common.staging_buffer import (
            staging_grid_tokens,
        )

        self.kv_manager = kv_manager
        self.staging_buffer = staging_buffer
        page_size = kv_manager.kv_buffer_tensors["page_size"]
        self.full_chunk_pages = (
            staging_grid_tokens(get_schedule().chunked_prefill_size, page_size)
            // page_size
        )

    def check_ready(
        self,
        req,
        kv_chunk_index_start: int,
        num_chunk_pages: int,
        session_id: Optional[str] = None,
    ) -> Tuple[bool, int, int, int, int]:
        """Check if staging offset and watermark are ready for this chunk.

        Args:
            req: transfer request with a ``.staging`` attribute.
            kv_chunk_index_start: page-level start index for this chunk.
            num_chunk_pages: number of pages in this chunk.
            session_id: identifier used for watermark lookup. Falls back to
                ``req.mooncake_session_id`` when *None* (mooncake compat).

        Returns (ready, chunk_idx, offset, round, end).
        offset == ALLOC_OVERSIZED means permanent failure (fall back to slice).
        offset == -1 means allocation pending (re-enqueue).
        """
        from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

        chunk_idx = (
            kv_chunk_index_start // self.full_chunk_pages
            if self.full_chunk_pages > 0
            else 0
        )

        stg = req.staging
        if stg is None or chunk_idx >= len(stg.offsets):
            return (False, chunk_idx, -1, 0, -1)

        c_offset = stg.offsets[chunk_idx]
        if c_offset == StagingAllocator.ALLOC_OVERSIZED:
            return (False, chunk_idx, StagingAllocator.ALLOC_OVERSIZED, 0, -1)
        if c_offset < 0:
            return (False, chunk_idx, -1, 0, -1)

        c_round = stg.rounds[chunk_idx]
        c_end = stg.ends[chunk_idx]

        if session_id is None:
            session_id = req.mooncake_session_id
        if not self.kv_manager._is_watermark_ready(session_id, c_round, c_end):
            return (False, chunk_idx, c_offset, c_round, c_end)

        return (True, chunk_idx, c_offset, c_round, c_end)

    def transfer(
        self,
        session_id: str,
        prefill_kv_indices,
        dst_staging_ptr: int,
        dst_staging_size: int,
        target_info,
    ) -> int:
        """Execute staged transfer (gather + RDMA).

        Returns 0 on success, -1 to signal fallback to slice path.
        """
        try:
            return self.kv_manager.send_kvcache_staged(
                session_id,
                prefill_kv_indices,
                dst_staging_ptr,
                dst_staging_size,
                target_info.dst_tp_rank,
                target_info.dst_attn_tp_size,
                target_info.dst_kv_item_len,
                target_info.dst_kv_layer_ids,
                staging_buffer=self.staging_buffer,
                dst_slot_layer_ids=(
                    target_info.staging.slot_layer_ids
                    if target_info.staging is not None
                    else None
                ),
            )
        except Exception as e:
            raise RuntimeError(
                f"[Staging] KV transfer via staging buffer failed: {e}. "
                f"session={session_id}"
            ) from e


def _get_custom_mem_pool(device: str):
    """Get custom memory pool for staging buffer allocation (backend-agnostic).

    Returns (custom_mem_pool, pool_type) tuple. custom_mem_pool may be None
    if no custom pool is configured.
    """
    from sglang.srt.disaggregation.mooncake.utils import (
        init_mooncake_custom_mem_pool,
    )

    _, custom_mem_pool, pool_type = init_mooncake_custom_mem_pool(device)
    if custom_mem_pool is None and torch.device(device).type == "xpu":
        logger.info(
            "Staging buffer using the default XPU allocator (no custom mem pool)."
        )
    elif custom_mem_pool is None:
        logger.info(
            "Staging buffer using cudaMalloc (no custom mem pool). "
            "This works for all GPU architectures. "
            "For NVLink/MNNVL transport, set SGLANG_MOONCAKE_CUSTOM_MEM_POOL."
        )
    return custom_mem_pool, pool_type


def _bare_device_type(device_type: str) -> str:
    """Strip any index, so server_args.device="cuda:0" cannot yield "cuda:0:0"."""
    return torch.device(device_type).type


def init_staging_buffers(
    register_fn,
    kv_args,
    count: int,
    chunked_prefill_size: int,
    *,
    device_type: str,
) -> list:
    """Create prefill-side staging buffers, each sized to one prefill chunk.

    Sizing to one chunk (``chunked_prefill_size`` tokens of this rank's KV) means
    a chunk can never be too large for the buffer.
    """
    from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

    full_chunk_pages = max(1, chunked_prefill_size // kv_args.page_size)
    size_bytes = full_chunk_pages * sum(kv_args.kv_item_lens)
    gpu_id = kv_args.gpu_id
    device = f"{_bare_device_type(device_type)}:{gpu_id}"

    custom_mem_pool, _ = _get_custom_mem_pool(device)

    buffers = []
    for _ in range(count):
        buf = StagingBuffer(size_bytes, device, gpu_id, custom_mem_pool=custom_mem_pool)
        register_fn(buf.get_ptr(), buf.get_size())
        buffers.append(buf)
    return buffers


def init_staging_allocator(register_fn, kv_args, *, device_type: str):
    """Create decode-side staging ring-buffer allocator and register with transport.

    ``register_fn`` is called as ``register_fn(ptr, size)`` to hand the region to
    the transport backend. Returns a StagingAllocator.
    """
    from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator
    from sglang.srt.environ import envs

    pool_size_mb = envs.SGLANG_DISAGG_STAGING_POOL_SIZE_MB.get()
    pool_size_bytes = pool_size_mb * 1024 * 1024
    gpu_id = kv_args.gpu_id
    device = f"{_bare_device_type(device_type)}:{gpu_id}"

    custom_mem_pool, _ = _get_custom_mem_pool(device)
    allocator = StagingAllocator(pool_size_bytes, device, gpu_id, custom_mem_pool)
    register_fn(allocator.get_base_ptr(), allocator.get_total_size())
    return allocator


def handle_staging_req(
    req: StagingReq,
    staging_allocator,
    kv_args,
    attn_tp_size: int,
    prefill_attn_tp_size: int,
    room_receivers: dict,
    room_bootstrap: dict,
):
    """Allocate staging for a chunk on-demand and send STAGING_RSP to prefill.

    Deduplicates: multiple prefill TP ranks requesting the same (room, chunk_idx)
    only allocate once.  Sends ALLOC_OVERSIZED on permanent failure.
    """
    from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

    room = req.room
    chunk_idx = req.chunk_idx
    chunk_num_pages = req.num_pages
    session_id = req.session_id
    requester_pp_rank = req.pp_rank

    if staging_allocator is None:
        logger.warning(
            "STAGING_REQ ignored: allocator is None room=%s chunk=%s",
            room,
            chunk_idx,
        )
        return

    receiver = room_receivers.get(room)
    if receiver is None:
        logger.warning(
            "STAGING_REQ dropped: no receiver for room=%s chunk=%s session=%s",
            room,
            chunk_idx,
            session_id,
        )
        return
    infos = receiver.chunk_staging_infos

    if chunk_idx < len(infos) and infos[chunk_idx][0] >= 0:
        _, offset, rnd, end, _ = infos[chunk_idx]
    elif (
        chunk_idx < len(infos)
        and infos[chunk_idx][1] == StagingAllocator.CHUNK_SCATTERED
    ):
        # Another prefill writer's request (sent on a separate socket) can land
        # after this chunk already scattered; a fresh allocation would never be
        # scattered and would pin the ring until the room times out.
        return
    elif (
        chunk_idx < len(infos)
        and infos[chunk_idx][1] == StagingAllocator.ALLOC_OVERSIZED
    ):
        offset, rnd, end = StagingAllocator.ALLOC_OVERSIZED, 0, -1
    else:
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_staging_layout,
            resolve_total_kv_heads,
        )

        page_size = kv_args.page_size
        kv_item_lens = kv_args.kv_item_lens
        num_kv_layers = len(kv_item_lens) // 2
        decode_bytes_per_token = kv_item_lens[0] // page_size
        total_kv_heads = resolve_total_kv_heads(kv_args, attn_tp_size)
        dst_heads_per_rank = max(1, total_kv_heads // max(1, attn_tp_size))
        bytes_per_head_per_token = decode_bytes_per_token // dst_heads_per_rank
        dst_tp_rank = kv_args.engine_rank % max(1, attn_tp_size)

        chunk_tokens = chunk_num_pages * page_size
        _, _, required = compute_staging_layout(
            prefill_attn_tp_size,
            attn_tp_size,
            dst_tp_rank,
            total_kv_heads,
            chunk_tokens,
            bytes_per_head_per_token,
            num_kv_layers,
        )
        # XFER-1: TP-down state chunk (SWA window + DFLASH ring) of a stated size.
        # p1207 port: 1207 decodes STAGING_REQ into a typed StagingReq (no raw frames), which has no
        # field for the XSTATE size, so this stays inert unless the wire message carries one.
        _xstate_bytes = getattr(req, "xstate_bytes", None)
        if _xstate_bytes:
            required = int(_xstate_bytes)
        result = staging_allocator.assign(required)
        if result is None:
            logger.error(
                "[STAGING_REQ] alloc failed room=%s chunk=%d (need %d bytes, "
                "buffer total=%d bytes). Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB.",
                room,
                chunk_idx,
                required,
                staging_allocator.total_size,
            )
            offset, rnd, end = StagingAllocator.ALLOC_OVERSIZED, 0, -1
            while len(infos) <= chunk_idx:
                infos.append((-1, -1, 0, -1, 0))
            infos[chunk_idx] = (
                -1,
                StagingAllocator.ALLOC_OVERSIZED,
                0,
                -1,
                chunk_num_pages,
            )
        else:
            alloc_id, offset, rnd = result
            end = offset + required
            while len(infos) <= chunk_idx:
                infos.append((-1, -1, 0, -1, 0))
            infos[chunk_idx] = (alloc_id, offset, rnd, end, chunk_num_pages)

    bootstrap_infos = room_bootstrap.get(room)
    if bootstrap_infos:
        frames = legacy.encode(
            StagingRsp(
                room=room,
                chunk_idx=chunk_idx,
                offset=offset,
                round=rnd,
                end=end,
                session_id=session_id,
            )
        )
        for bi in bootstrap_infos:
            if requester_pp_rank is not None and bi["pp_rank"] != requester_pp_rank:
                continue
            try:
                sock, lock = receiver._connect_to_bootstrap_server(bi)
                with lock:
                    sock.send_multipart(frames)
            except Exception:
                pass


class StagingManagerMixin:
    """Shared STAGING_REQ handling for KV managers that support staging.

    Mixed into the managers whose decode thread receives STAGING_REQ messages
    (currently Mooncake and NIXL). Expects the concrete manager to provide
    ``_staging_handler``, ``_staging_ctx``, ``kv_args`` and ``attn_tp_size``.
    """

    def set_kv_buffer_tensors(
        self,
        k_buffers: list,
        v_buffers: list,
        page_size: int,
        slot_layer_ids: Optional[List[int]] = None,
    ):
        # slot_layer_ids follows the staging slot order (every k_buffer, then
        # every v_buffer), which is not kv_args.kv_layer_ids once a draft exists.
        self.kv_buffer_tensors = build_staging_kv_buffer_info(
            k_buffers=k_buffers,
            v_buffers=v_buffers,
            page_size=page_size,
            slot_layer_ids=slot_layer_ids,
        )

    def _is_watermark_ready(
        self, session_id: str, alloc_round: int, alloc_end: int
    ) -> bool:
        return is_watermark_ready(self._staging_ctx, session_id, alloc_round, alloc_end)

    def _handle_staging_req(self, req: StagingReq):
        room = req.room
        session_id = req.session_id
        handler = self._staging_handler
        assert handler is not None, (
            "STAGING_REQ received before staging handler initialized"
        )
        decode_req = handler._room_to_decode_req.get(room)
        if decode_req is None:
            logger.warning(
                "STAGING_REQ received for unregistered room=%s, skipping",
                room,
            )
            return
        prefill_tp = decode_req.kv_receiver.prefill_info.attn_tp_size
        handle_staging_req(
            req,
            self._staging_ctx.allocator,
            self.kv_args,
            self.attn_tp_size,
            prefill_tp,
            self._staging_ctx.room_receivers,
            self._staging_ctx.room_bootstrap,
        )

        receiver = self._staging_ctx.room_receivers.get(room)
        if receiver is not None:
            handler.register_wm_subscriber(receiver, session_id)


def prefetch_staging_reqs(
    room: int,
    transfer_infos: dict,
    kv_buffer_tensors: dict,
    chunked_prefill_size: int,
    staging_requested: set,
    prefetch_sockets: dict,
    requester_pp_rank: Optional[int] = None,
    upto_tokens: Optional[int] = None,
) -> None:
    """Send STAGING_REQ for all chunks before the prefill forward starts.

    Called from the scheduler right after batch formation, so that decode
    allocates staging during the GPU forward pass. With upto_tokens, only the
    chunks covering the first upto_tokens tokens are requested: the decode ring
    frees in FIFO order, so a long prefill that reserves all of its chunks up
    front holds back every later transfer until its last chunk is written.
    """
    import zmq

    from sglang.srt.disaggregation.common.staging_buffer import staging_grid_tokens
    from sglang.srt.utils.network import NetworkAddress

    page_size = kv_buffer_tensors["page_size"]
    full_chunk_pages = staging_grid_tokens(chunked_prefill_size, page_size) // page_size

    for session_id, tinfo in transfer_infos[room].items():
        if tinfo.is_dummy:
            continue
        total_pages = len(tinfo.dst_kv_indices)
        if total_pages == 0:
            continue
        num_chunks = (total_pages + full_chunk_pages - 1) // full_chunk_pages
        if upto_tokens is not None:
            upto_pages = (upto_tokens + page_size - 1) // page_size
            num_chunks = min(
                num_chunks, (upto_pages + full_chunk_pages - 1) // full_chunk_pages
            )

        for chunk_idx in range(num_chunks):
            stg_key = (room, chunk_idx, session_id)
            if stg_key in staging_requested:
                continue
            staging_requested.add(stg_key)

            remaining = total_pages - chunk_idx * full_chunk_pages
            chunk_pages = min(full_chunk_pages, remaining)
            try:
                na = NetworkAddress(tinfo.endpoint, tinfo.dst_port)
                ep = na.to_tcp()
                if ep not in prefetch_sockets:
                    sock = zmq.Context.instance().socket(zmq.PUSH)
                    if na.is_ipv6:
                        sock.setsockopt(zmq.IPV6, 1)
                    sock.connect(ep)
                    prefetch_sockets[ep] = sock
                request = StagingReq(
                    room=room,
                    chunk_idx=chunk_idx,
                    num_pages=chunk_pages,
                    session_id=session_id,
                    pp_rank=requester_pp_rank,
                )
                prefetch_sockets[ep].send_multipart(legacy.encode(request))
            except Exception:
                staging_requested.discard(stg_key)


# ----------------------------------------------------------------------
# XFER-2 tracing: wrap the decode-side poll and its gloo reductions.
# ----------------------------------------------------------------------
_X2_D_PAIRS = [
    ("d.lag.reg->sreq1", "d_reg", "d_sreq1"),
    ("d.lag.sreq1->chunk1", "d_sreq1", "d_chunk1"),
    ("d.lag.chunk1->chunkN", "d_chunk1", "d_chunkN"),
    ("d.lag.chunkN->success", "d_chunkN", "d_success"),
    ("d.lag.status1->success", "d_status1", "d_success"),
    ("d.lag.success->scatter_done", "d_success", "d_scatter_done"),
    ("d.lag.scatter_done->commit", "d_scatter_done", "d_commit"),
    ("d.lag.success->commit", "d_success", "d_commit"),
    ("d.lag.reg->commit", "d_reg", "d_commit"),
]
_x2_installed = False


def _x2_install_decode_wrappers():
    global _x2_installed
    if _x2_installed:
        return
    _x2_installed = True
    from sglang.srt.disaggregation import decode as _dec
    from sglang.srt.disaggregation import utils as _ut
    from sglang.srt.disaggregation.base import KVPoll

    orig_poll = _dec.poll_and_all_reduce_with_staging
    orig_arp = _ut._all_reduce_polls
    orig_flags = _dec.all_reduce_flags

    def arp(*args, **kw):
        t = X2.now()
        r = orig_arp(*args, **kw)
        X2.add("d.ar_polls", X2.now() - t, n=1)
        X2.add("d.ar_polls_len", 0.0, n=len(r) if r else 0)
        return r

    def flags(*args, **kw):
        t = X2.now()
        r = orig_flags(*args, **kw)
        X2.add("d.ar_flags", X2.now() - t)
        return r

    def poll(*args, **kw):
        decode_reqs = args[0] if args else kw["decode_reqs"]
        t = X2.now()
        res = orig_poll(*args, **kw)
        t1 = X2.now()
        X2.add("d.poll", t1 - t)
        X2.add("d.poll_q", 0.0, n=len(decode_reqs))
        ok = int(KVPoll.Success)
        for dr, p in zip(decode_reqs, res):
            if p == ok:
                room = dr.req.bootstrap_room
                X2.mark(room, "d_commit", t1)
                X2.finish(room, _X2_D_PAIRS)
        return res

    _ut._all_reduce_polls = arp
    _dec.poll_and_all_reduce_with_staging = poll
    _dec.all_reduce_flags = flags
