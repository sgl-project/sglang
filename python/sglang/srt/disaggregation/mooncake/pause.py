"""Scheduler-owned restart of a partially sent Mooncake request."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from queue import Empty
from typing import TYPE_CHECKING, Optional

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mooncake.wire.v2 import (
    PAUSE_VERSION,
    PauseMessage,
    PauseStep,
)
from sglang.srt.disaggregation.utils import end_network_transfer
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.req import Req

RETRY_INTERVAL = 0.25


@dataclass(frozen=True)
class PauseRooms:
    old_room: int
    new_room: int
    target: tuple[str, int]

    def matches(self, msg: PauseMessage) -> bool:
        return (
            self.old_room == msg.old_room
            and self.new_room == msg.new_room
            and self.target == (msg.host, msg.port)
        )


@dataclass
class PauseAttempt:
    req: Req
    rooms: PauseRooms
    next_send: float = 0.0
    parked: bool = False
    resume_requested: bool = False
    resumed: bool = False
    cancelled: bool = False
    reply_deadline: Optional[float] = None


def _messages(manager):
    while True:
        try:
            yield manager.pause_messages.get_nowait()
        except Empty:
            return


def _release_for_pause(scheduler, req: Req) -> None:
    scheduler.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
    release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
    req.reset_for_retract()
    req.advance_cache_request_handle()


def _can_resume(scheduler) -> bool:
    return (
        not scheduler.pause_state.paused and not scheduler.weight_updater.offload_tags
    )


class PrefillRetractPause:
    def __init__(self, bootstrap: PrefillBootstrapQueue):
        self.scheduler = bootstrap.scheduler
        self.manager = bootstrap.kv_manager
        self.draining = IndexedReqList(ListKind.PD_PAUSE_DRAINING, abort=self.abort)
        self.held = IndexedReqList(ListKind.PD_PAUSE_HELD, abort=self.abort)
        self.attempts: dict[int, PauseAttempt] = {}
        self.cancelled: dict[int, tuple[PauseRooms, float, float, bool]] = {}

    def request_lists(self):
        return {self.draining.kind: self.draining, self.held.kind: self.held}

    def start(self, req: Req) -> None:
        # Replay plain text requests before any final send.
        sender = req.disagg_kv_sender
        if (
            req.finished()
            or req.to_finish is not None
            or req.pending_bootstrap
            or req.inflight_steps
            or req.start_send_idx <= 0
            or req.start_send_idx >= len(req.origin_input_ids)
            or getattr(sender, "kv_mgr", None) is not self.manager
            or req.return_logprob
            or not req.resumable_by_rebootstrap
            or req.session is not None
            or req.beam_group is not None
        ):
            return
        old_room = req.bootstrap_room
        target = self.manager.fence_pause_transfer(old_room)
        if target is None:
            return
        new_room = secrets.randbits(63)
        while (
            not new_room
            or new_room == old_room
            or new_room in self.manager.request_status
        ):
            new_room = secrets.randbits(63)
        self.attempts[old_room] = PauseAttempt(
            req, PauseRooms(old_room, new_room, target)
        )
        move([req], self.draining)

    def abort(self, request: AbortReq) -> None:
        for attempt in self.attempts.values():
            if request.matches(attempt.req.rid):
                attempt.cancelled = True
                attempt.next_send = 0.0

    def _send(self, attempt: PauseAttempt, step: PauseStep) -> None:
        self.manager.send_pause_message(
            attempt.rooms.target, step, attempt.rooms.old_room, attempt.rooms.new_room
        )

    def process(self) -> None:
        for msg in _messages(self.manager):
            if msg.step == PauseStep.CANCELLED:
                pending_cancel = self.cancelled.get(msg.old_room)
                if pending_cancel is not None and pending_cancel[0].matches(msg):
                    del self.cancelled[msg.old_room]
            attempt = self.attempts.get(msg.old_room)
            if attempt is None or not attempt.rooms.matches(msg):
                continue
            if msg.step == PauseStep.CANCEL:
                attempt.cancelled = True
            elif msg.step == PauseStep.CANCELLED:
                attempt.cancelled = True
                attempt.parked = True
            elif msg.step == PauseStep.PARKED:
                attempt.parked = True
                attempt.reply_deadline = None
            elif msg.step == PauseStep.RESUMED and attempt.resume_requested:
                attempt.resumed = True
        now = time.monotonic()
        for attempt in list(self.attempts.values()):
            self._advance(attempt, now)
        for room, (rooms, next_send, expiry, drain) in list(self.cancelled.items()):
            if now >= expiry:
                del self.cancelled[room]
            elif now >= next_send:
                self.manager.send_pause_message(
                    rooms.target, PauseStep.CANCEL, room, rooms.new_room
                )
                if drain:
                    self.manager.send_pause_message(
                        rooms.target, PauseStep.DRAINED, room, rooms.new_room
                    )
                self.cancelled[room] = rooms, now + RETRY_INTERVAL, expiry, drain

    def _advance(self, attempt: PauseAttempt, now: float) -> None:
        req, room = attempt.req, attempt.rooms.old_room
        due = now >= attempt.next_send
        if due:
            attempt.next_send = now + RETRY_INTERVAL
        if req.owner_list is self.draining:
            if self.manager.request_status.get(room) == KVPoll.Failed:
                attempt.cancelled = True
            drained = self.manager.pause_transfer_drained(room)
            if due:
                self._send(
                    attempt, PauseStep.CANCEL if attempt.cancelled else PauseStep.PARK
                )
                if drained:
                    self._send(attempt, PauseStep.DRAINED)
            # A timeout cannot prove the sender stopped reading KV. Only
            # bound the wait for the peer once local completion is certain.
            if not drained:
                return
            if not attempt.parked:
                if attempt.reply_deadline is None:
                    attempt.reply_deadline = now + self.manager.bootstrap_timeout
                if now < attempt.reply_deadline:
                    return
                attempt.cancelled = True
            req.disagg_kv_sender.clear()
            self.manager.retire_pause_fence(room)
            self.scheduler.release_prefill_sender(req, abort_sender=False)
            req.disagg_kv_sender = None
            if attempt.cancelled:
                self._cancel(attempt)
                return
            _release_for_pause(self.scheduler, req)
            req.start_send_idx = 0
            req.end_send_idx = -1
            req.disagg_decode_prefix_len = 0
            req.early_send_prefix_end = None
            req.time_stats.reset_prefill_retry_time()
            move([req], self.held)
        if attempt.cancelled:
            self._cancel(attempt)
        elif _can_resume(self.scheduler):
            if attempt.resumed:
                req.bootstrap_room = attempt.rooms.new_room
                del self.attempts[room]
                self.scheduler._add_request_to_queue(req, is_retracted=True)
            elif attempt.reply_deadline is not None and now >= attempt.reply_deadline:
                self._cancel(attempt)
            elif due:
                if attempt.reply_deadline is None:
                    attempt.reply_deadline = now + self.manager.bootstrap_timeout
                attempt.resume_requested = True
                self._send(attempt, PauseStep.RESUME)
        else:
            attempt.reply_deadline = None

    def _cancel(self, attempt: PauseAttempt) -> None:
        self._send(attempt, PauseStep.CANCEL)
        if not attempt.parked:
            self._send(attempt, PauseStep.DRAINED)
        rooms = attempt.rooms
        now = time.monotonic()
        self.cancelled[rooms.old_room] = (
            rooms,
            now + RETRY_INTERVAL,
            now + self.manager.bootstrap_timeout,
            not attempt.parked,
        )
        del self.attempts[rooms.old_room]
        self.scheduler.request_retirer.abort(attempt.req)


class DecodeRetractPause:
    def __init__(self, transfer: DecodeTransferQueue, manager):
        self.transfer = transfer
        self.scheduler = transfer.scheduler
        self.manager = manager
        self.draining = IndexedReqList(
            ListKind.PD_PAUSE_DRAINING, abort=self.abort, req_of=lambda entry: entry.req
        )
        self.held = IndexedReqList(ListKind.PD_PAUSE_HELD, abort=self.abort)
        self.attempts: dict[int, PauseAttempt] = {}
        # Duplicate controls can arrive after requeue or terminal cancellation.
        self.replies: dict[int, tuple[PauseRooms, PauseStep, float]] = {}

    def request_lists(self):
        return {self.draining.kind: self.draining, self.held.kind: self.held}

    def abort(self, request: AbortReq) -> None:
        for attempt in self.attempts.values():
            if request.matches(attempt.req.rid):
                attempt.cancelled = True
                attempt.next_send = 0.0

    def _send(self, attempt: PauseAttempt, step: PauseStep) -> None:
        self.manager.send_pause_message(
            attempt.rooms.target, step, attempt.rooms.old_room, attempt.rooms.new_room
        )

    def _reply(self, rooms: PauseRooms, step: PauseStep) -> None:
        self.manager.send_pause_message(
            rooms.target, step, rooms.old_room, rooms.new_room
        )

    def _resumed_receiver(self, room: int):
        prealloc = self.scheduler.disagg_decode_prealloc_queue
        for queue in (prealloc.queue, self.transfer.queue):
            for entry in queue.items():
                if entry.req.bootstrap_room == room:
                    return entry.kv_receiver
        return None

    def _remember_reply(self, rooms: PauseRooms, step: PauseStep) -> None:
        self.replies[rooms.old_room] = (
            rooms,
            step,
            time.monotonic() + self.manager.waiting_timeout,
        )
        self._reply(rooms, step)

    def _take_receive(self, msg: PauseMessage) -> Optional[PauseAttempt]:
        for entry in self.transfer.queue.items():
            req = entry.req
            if req.bootstrap_room != msg.old_room:
                continue
            receiver = entry.kv_receiver
            if (
                receiver.wire_version != PAUSE_VERSION
                or entry.awaiting_publish
                or entry.pending_metadata is not None
                or receiver.init_time is None
                or receiver.conclude_state == KVPoll.Success
            ):
                return None
            (peer,) = receiver.bootstrap_infos
            target = (peer["rank_ip"], peer["rank_port"])
            if target != (msg.host, msg.port):
                return None
            attempt = PauseAttempt(req, PauseRooms(msg.old_room, msg.new_room, target))
            self.attempts[msg.old_room] = attempt
            move([entry], self.draining)
            return attempt
        return None

    def _release_receive(self, attempt: PauseAttempt, entry: DecodeRequest) -> None:
        req = attempt.req
        cache = self.transfer.tree_cache
        end_network_transfer(
            kv_storage_of(cache.req_to_token_pool, cache.token_to_kv_pool_allocator),
            req,
        )
        entry.kv_receiver.clear()
        self.manager.clear_deferred_abort_state(attempt.rooms.old_room)
        idx = entry.metadata_buffer_index
        self.transfer.metadata_buffers.clear_slot(idx)
        self.transfer.req_to_metadata_buffer_idx_allocator.free(idx)
        if attempt.cancelled:
            self._cancel(attempt)
        else:
            _release_for_pause(self.scheduler, req)
            move([req], self.held)
            attempt.parked = True
            self._send(attempt, PauseStep.PARKED)

    def _cancel(self, attempt: PauseAttempt) -> None:
        req = attempt.req
        if req.finished():
            self.scheduler.request_retirer.release(req, checkpoint=False)
        else:
            self.scheduler.request_retirer.abort(
                req, reason=FINISH_ABORT("Disaggregated prefill restart was cancelled.")
            )
        del self.attempts[attempt.rooms.old_room]
        self._remember_reply(attempt.rooms, PauseStep.CANCELLED)

    def _receive(self, msg: PauseMessage) -> None:
        room = msg.old_room
        attempt = self.attempts.get(room)
        if attempt is None:
            reply = self.replies.get(room)
            if reply is not None and reply[0].matches(msg):
                rooms, step, _ = reply
                if msg.step == PauseStep.CANCEL and step == PauseStep.RESUMED:
                    receiver = self._resumed_receiver(rooms.new_room)
                    if receiver is not None:
                        receiver.abort()
                    self._remember_reply(rooms, PauseStep.CANCELLED)
                else:
                    self._reply(rooms, step)
                return
            if msg.step not in (PauseStep.PARK, PauseStep.DRAINED, PauseStep.CANCEL):
                return
            attempt = self._take_receive(msg)
            if attempt is None:
                # Destination publication, when supported, is synchronous
                # with joining the transfer queue. A missing receiver has
                # already left the queue and cannot agree to replay.
                self.manager.send_pause_message(
                    (msg.host, msg.port), PauseStep.CANCELLED, room, msg.new_room
                )
                return
        if not attempt.rooms.matches(msg):
            return
        if msg.step == PauseStep.CANCEL:
            attempt.cancelled = True
        elif msg.step == PauseStep.DRAINED:
            if attempt.parked:
                self._send(attempt, PauseStep.PARKED)
            else:
                entry = next(e for e in self.draining.items() if e.req is attempt.req)
                attempt.cancelled |= (
                    self.manager.request_status.get(room) == KVPoll.Failed
                )
                self._release_receive(attempt, entry)
        elif msg.step == PauseStep.RESUME:
            attempt.resume_requested = True
            if attempt.parked and not _can_resume(self.scheduler):
                # A deliberate weight-update pause can outlast bootstrap_timeout.
                self._send(attempt, PauseStep.PARKED)

    def process(self) -> None:
        now = time.monotonic()
        for room, (rooms, step, expiry) in list(self.replies.items()):
            if now < expiry:
                continue
            # A late retry or cancellation still belongs to a live receiver.
            if (
                step == PauseStep.RESUMED
                and self._resumed_receiver(rooms.new_room) is not None
            ):
                self.replies[room] = rooms, step, now + self.manager.waiting_timeout
            else:
                del self.replies[room]
        for msg in _messages(self.manager):
            self._receive(msg)
        for attempt in list(self.attempts.values()):
            if (
                not attempt.parked
                and self.manager.request_status.get(attempt.rooms.old_room)
                == KVPoll.Failed
            ):
                attempt.cancelled = True
            if attempt.cancelled:
                if attempt.parked:
                    self._cancel(attempt)
                else:
                    # A failed or cancelled stream can end before an unsettled
                    # write releases its memory. The draining list stays busy.
                    req = attempt.req
                    if not req.finished():
                        req.finish_outside_step(
                            FINISH_ABORT("Disaggregated prefill restart was cancelled.")
                        )
                        self.scheduler.output_streamer.stream_output(
                            [req], req.return_logprob
                        )
                    if now >= attempt.next_send:
                        attempt.next_send = now + RETRY_INTERVAL
                        self._send(attempt, PauseStep.CANCEL)
            elif (
                attempt.parked
                and attempt.resume_requested
                and _can_resume(self.scheduler)
            ):
                attempt.req.bootstrap_room = attempt.rooms.new_room
                self.scheduler.disagg_decode_prealloc_queue.add(attempt.req)
                del self.attempts[attempt.rooms.old_room]
                self._remember_reply(attempt.rooms, PauseStep.RESUMED)
