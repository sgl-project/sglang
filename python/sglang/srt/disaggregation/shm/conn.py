"""SHM bindings for the common PD lifecycle and versioned control plane."""

from __future__ import annotations

import logging
import queue
import secrets
import threading
import time

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import v1
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    KvStatus,
    WireError,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    TransferKVChunk,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.shm.pages import Pages, head_slice
from sglang.srt.disaggregation.shm.ring import SLOT_BYTES, SLOTS, Ring
from sglang.srt.disaggregation.shm.transport import PACKED, STAGING, Peer, ShmTransport
from sglang.srt.disaggregation.shm.wire import (
    BODIES,
    VERSION,
    Chunk,
    Destination,
    Export,
    Target,
)
from sglang.srt.disaggregation.transport.base import Status
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)


class Receive(msgspec.Struct):
    generation: bytes
    pages: np.ndarray
    aux: int
    progress: dict[int, int]
    prefill_tp: int


def _check_aux(args, index):
    if (
        index is None
        or index < 0
        or any(
            (index + 1) * n > size
            for n, size in zip(args.aux_item_lens, args.aux_data_lens)
        )
    ):
        raise ValueError("Invalid local SHM aux row")


class ShmKVManager(CommonKVManager):
    supported_versions = {1: (VERSION.transport_ver, VERSION.transport_ver)}
    wire_bodies = BODIES
    supports_deferred_decode_kv_release = True

    def __init__(self, args, disaggregation_mode, server_args, is_mla_backend=False):
        parallel = get_parallel()
        if (
            parallel.attn_tp_size not in (1, 2)
            or parallel.attn_cp_size != 1
            or parallel.pp_size != 1
            or parallel.attn_dcp_size != 1
            or parallel.enable_kv_cache_sharding
            or parallel.nnodes != 1
            or args.state_types
            or args.num_draft_entries
            or is_mla_backend
            or server_args.enable_pd_role_switch
            or server_args.enable_hisparse
            or envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get() == "INTRA_NODE_NVLINK"
        ):
            raise ValueError(
                "SHM requires single-node TP1/TP2 BF16 MHA/GQA, no extra state, speculation or role switch"
            )
        self.prefill = disaggregation_mode == DisaggregationMode.PREFILL
        self.lock = threading.RLock()
        self.peers = {}
        self.receives = {}
        self.work = queue.Queue()
        self.threads = []
        self.ring = None
        self.timeout = envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
        self.pages = Pages(args, parallel.attn_tp_size)
        self.stream = torch.cuda.Stream(device=args.gpu_id)
        self.transport = ShmTransport(self.stream)
        if self.prefill:
            self.transport.register(
                PACKED, self.pages.buffer.data_ptr(), SLOT_BYTES, args.gpu_id
            )
        try:
            if not self.prefill:
                self.ring = Ring(args.gpu_id)
                self.transport.register(STAGING, self.ring.ptr, SLOTS * SLOT_BYTES, -1)
            super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        except BaseException:
            self.transport.close()
            if self.ring:
                self.ring.close()
            raise
        if self.prefill:
            self._start(self._send_loop)
        else:
            self.threads.append(self._start_heartbeat_checker_thread())
        self._start(self._control_loop)

    def _start(self, target):
        thread = threading.Thread(
            target=run_on_device, args=(self.kv_args.gpu_id, target), daemon=True
        )
        self.threads.append(thread)
        thread.start()

    def teardown(self):
        if self._stopped:
            return
        self._stopped = True
        if not self.prefill:
            self._heartbeat_shutdown.set()
        self.work.put(None)
        for thread in self.threads:
            thread.join()
        self.stream.synchronize()
        self.transport.close()
        for target in self.peers.values():
            target.peer.ring.close()
        if self.ring:
            self.ring.close()
        self.server_socket.close(0)
        for sock in (*self._socket_cache.values(), *self._monitor_cache.values()):
            sock.close(0)
        self._zmq_ctx.term()

    def build_registration_frames(self, *, version):
        args = self.kv_args
        body = WireRegister(
            host=self.local_ip,
            port=self.rank_port,
            export=0,
            tp_rank=self.attn_tp_rank,
            attn_tp_size=self.attn_tp_size,
            kv_item_len=self.pages.item,
            num_kv_buffers=len(args.kv_data_ptrs),
            num_aux_buffers=len(args.aux_data_ptrs),
            aux_item_lens=list(args.aux_item_lens),
            staging_total_size=SLOTS * SLOT_BYTES,
        )
        export = Export(
            self.ring.name,
            self.pages.total_heads,
            self.pages.head_bytes,
            self.pages.page_size,
        )
        return self.wire_codec.encode(
            body, version=version, blobs=[msgspec.msgpack.encode(export)]
        )

    def build_transfer_frames(self, *, version, bootstrap_room, **fields):
        body, blobs = v1.encode_transfer(
            room=bootstrap_room, host=self.local_ip, port=self.rank_port, **fields
        )
        # SHM appends a request nonce so an old chunk cannot write a
        # different request reusing this room and the same physical pages.
        blobs.append(self.receives[bootstrap_room].generation)
        return self.wire_codec.encode(body, version=version, blobs=blobs)

    def _control_loop(self):
        def recv():
            return (
                self.server_socket.recv_multipart()
                if self.server_socket.poll(200)
                else None
            )

        self._serve_control_messages(recv, self.decode_versioned, self._handle)

    def _handle(self, message):
        body = message.body
        try:
            if self.prefill:
                if isinstance(body, WireRegister):
                    self._register(body, message)
                elif isinstance(body, WireTransfer):
                    self._transfer(body, message)
                elif isinstance(body, AbortNotification):
                    self._abort(body)
            elif isinstance(body, Chunk):
                self._receive(body, message.blobs)
            elif isinstance(body, AbortAck):
                self.on_abort_ack(body)
            elif isinstance(body, KvStatus) and body.status == KVPoll.Failed:
                self.apply_kv_status(body)
        except (ValueError, OSError, RuntimeError, OverflowError) as exc:
            if isinstance(body, Chunk):
                with self.lock:
                    req = self.receives.get(body.room)
                    if (
                        req
                        and req.generation == body.generation
                        and self.check_status(body.room) != KVPoll.Success
                    ):
                        self.record_failure(body.room, str(exc))
                        self.update_status(body.room, KVPoll.Failed)
            raise WireError(str(exc)) from exc

    def _register(self, body, message):
        key = (body.host, body.port)
        self.note_peer_wire_version(*key, message.version)
        args = self.kv_args
        old = self.peers.pop(key, None)
        export = msgspec.msgpack.decode(message.blob(body.export), type=Export)
        first, count, _ = head_slice(
            self.attn_tp_size,
            body.attn_tp_size,
            self.attn_tp_rank,
            body.tp_rank,
            self.pages.total_heads,
        )
        if (
            export.total_heads != self.pages.total_heads
            or export.head_bytes != self.pages.head_bytes
            or export.page_size != self.pages.page_size
            or body.kv_item_len * body.attn_tp_size
            != self.pages.item * self.attn_tp_size
            or body.num_kv_buffers != len(args.kv_data_ptrs)
            or body.aux_item_lens != list(args.aux_item_lens)
            or body.staging_total_size != SLOTS * SLOT_BYTES
        ):
            raise WireError("Incompatible SHM registration")
        peer = (
            old.peer
            if old is not None and old.peer.ring.name == export.name
            else Peer(Ring(args.gpu_id, export.name))
        )
        self.peers[key] = Target(peer, body.tp_rank, body.attn_tp_size, first, count)

    def _transfer(self, body, message):
        key = (body.host, body.port)
        target = self.peers.get(key)
        if target is None:
            self.drop_from_unregistered(body)
            return
        if (
            body.is_dummy
            or body.required_dst_info_num != max(1, target.tp // self.attn_tp_size)
            or body.state_indices
            or body.device_kv_indices is not None
            or len(message.blobs) != 2
            or len(message.blobs[-1]) != 16
        ):
            raise WireError("Invalid SHM transfer metadata")
        indices = v1.parse_transfer_indices(message)
        dest = Destination(
            *key,
            body.required_dst_info_num,
            body.decode_prefix_len,
            len(indices.kv),
            message.blobs[-1],
            target,
        )
        with self.lock:
            if self.request_status.get(body.room) not in (None, KVPoll.Bootstrapping):
                return
            infos = self.transfer_infos.setdefault(body.room, {})
            if any(
                info.target.tp != target.tp
                or info.pages != dest.pages
                or info.decode_prefix_len != dest.decode_prefix_len
                or (info.target.rank == target.rank and address != key)
                for address, info in infos.items()
            ):
                raise WireError("Inconsistent SHM decode rank metadata")
            infos[key] = dest
            if len(infos) == body.required_dst_info_num:
                self._on_transfer_info_ready(body.room)

    def _abort(self, body):
        with self.lock:
            if self.request_status.get(body.room) not in (None, KVPoll.Success):
                self.update_status(body.room, KVPoll.Failed)
            target = body.deferred_ack_target()
            if target and self.enable_deferred_decode_kv_release:
                self.register_deferred_ack_target(body.room, target)
                self._maybe_ack_drained_abort(body.room)

    def add_transfer_request(
        self,
        bootstrap_room,
        kv_indices,
        index_slice,
        is_last,
        aux_index=None,
        state_indices=None,
        num_kv_tokens=None,
        wait_event=None,
        indices_event=None,
        trace_ctx=None,
    ):
        if state_indices:
            raise ValueError("SHM cannot transfer extra state")
        if wait_event is None:
            wait_event = torch.cuda.current_stream(self.kv_args.gpu_id).record_event()
        record = self.send_record(bootstrap_room)
        self.note_send_enqueued(bootstrap_room)
        self.work.put(
            TransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=kv_indices,
                index_slice=index_slice,
                is_last_chunk=is_last,
                prefill_aux_index=aux_index,
                state_indices=None,
                wait_event=wait_event,
                indices_event=indices_event,
                send_record=record,
            )
        )

    def _cancelled(self, chunk):
        return (
            self._stopped
            or self.check_status(chunk.room) == KVPoll.Failed
            or (self._send_records or {}).get(chunk.room) is not chunk.send_record
        )

    def _send_loop(self):
        while not self._stopped:
            chunk = self.work.get()
            if chunk is None:
                return
            room = chunk.room
            with self.lock:
                if self._cancelled(chunk):
                    self.note_send_finished(room, chunk.send_record)
                    continue
                self._add_staging_outstanding(room, 1)
            try:
                if chunk.indices_event is not None:
                    chunk.indices_event.synchronize()
                self.stream.wait_event(chunk.wait_event)
                with torch.cuda.stream(self.stream):
                    self._send_chunk(chunk)
                with self.lock:
                    if chunk.is_last_chunk and not self._cancelled(chunk):
                        # Decode alone can declare its device KV ready.
                        self.conclude_transfer(
                            bootstrap_room=room, status=KVPoll.Success, targets=[]
                        )
            except Exception as exc:
                logger.exception("SHM send failed for room %s", room)
                try:
                    self.stream.synchronize()
                except RuntimeError:
                    self.poison_deferred_ack_room(room)
                with self.lock:
                    if not self._cancelled(chunk):
                        self.conclude_failure(
                            bootstrap_room=room, failure_reason=str(exc)
                        )
            finally:
                with self.lock:
                    self.note_send_finished(room, chunk.send_record)
                    self._pop_staging_outstanding(room)
                    self._maybe_ack_drained_abort(room)

    def _send_chunk(self, chunk):
        args = self.kv_args
        with self.lock:
            if self._cancelled(chunk):
                return
            destinations = list(self.transfer_infos[chunk.room].values())
        start = chunk.index_slice.start or 0
        count = len(chunk.prefill_kv_indices)
        if not destinations or any(
            start + count > dest.pages
            or (chunk.is_last_chunk and start + count != dest.pages)
            for dest in destinations
        ):
            raise ValueError("Mismatched SHM page count")
        aux = []
        if chunk.is_last_chunk:
            with self.lock:
                if self._cancelled(chunk):
                    return
                index = chunk.prefill_aux_index
                _check_aux(args, index)
                aux = [
                    AuxDataCodec.serialize_data_from_buffer(ptr + index * size, size)
                    for ptr, size in zip(args.aux_data_ptrs, args.aux_item_lens)
                ]
        per_slot = SLOT_BYTES // self.pages.stride
        for offset in range(0, max(count, 1), per_slot):
            pages = chunk.prefill_kv_indices[offset : offset + per_slot]
            final = chunk.is_last_chunk and offset + len(pages) == count
            if len(pages):
                with self.lock:
                    if self._cancelled(chunk):
                        return
                    self.pages.pack(pages)
            for dest in destinations:
                if self._cancelled(chunk):
                    raise InterruptedError("Room closed")
                slot, ticket = (-1, b"")
                target = dest.target
                if len(pages):
                    step = len(pages) * self.pages.bytes_per_head
                    slot, ticket = self._write(
                        chunk, target.peer, target.first * step, target.count * step
                    )
                body = Chunk(
                    chunk.room,
                    dest.generation,
                    self.attn_tp_rank,
                    start + offset,
                    len(pages),
                    slot,
                    ticket,
                    final,
                )
                send_aux = final and self._is_aux_writer(
                    dst_tp_rank=target.rank, dst_attn_tp_size=target.tp
                )
                parts = self.wire_codec.encode(
                    body, version=VERSION, blobs=aux if send_aux else []
                )
                addr = NetworkAddress(dest.endpoint, dest.dst_port)
                self._send_multipart_locked(addr.to_tcp(), parts, is_ipv6=addr.is_ipv6)

    def _write(self, chunk, peer, offset, length):
        ring = peer.ring
        slot, ticket = ring.acquire(self.timeout, lambda: self._cancelled(chunk))
        try:
            ranges = np.array([[offset, slot * SLOT_BYTES, length]], dtype=np.uint64)
            handle = self.transport.write(peer, PACKED, STAGING, ranges)
            deadline = time.monotonic() + self.timeout
            while (result := self.transport.status(handle)).status is Status.PENDING:
                if time.monotonic() >= deadline:
                    raise TimeoutError("SHM D2H transfer timed out")
                time.sleep(0.00005)
            if result.status != Status.DONE:
                raise RuntimeError(result.reason)
        except BaseException:
            # FAILED alone does not prove a partially posted DMA has stopped.
            self.stream.synchronize()
            ring.cancel_unpublished(slot, ticket)
            raise
        ring.publish(slot, ticket, self.timeout)
        return slot, ticket

    def _receive(self, body, blobs):
        with self.lock:
            req = self.receives.get(body.room)
            if (
                req is None
                or req.generation != body.generation
                or self.check_status(body.room) in (KVPoll.Failed, KVPoll.Success)
            ):
                if body.count:
                    self.ring.discard(body.slot, body.ticket)
                return
            end = body.start + body.count
            _, heads, first = head_slice(
                req.prefill_tp,
                self.attn_tp_size,
                body.writer,
                self.attn_tp_rank,
                self.pages.total_heads,
            )
            if (
                body.writer in self.prefill_response_tracker.get(body.room, ())
                or body.start != req.progress.get(body.writer, 0)
                or body.count < 0
                or end > len(req.pages)
                or (body.final and end != len(req.pages))
            ):
                raise WireError("Unexpected SHM page range")
            if body.count:
                length = body.count * self.pages.bytes_per_head * heads
                if length > SLOT_BYTES:
                    raise WireError("Chunk exceeds SHM slot")
                with (
                    self.ring.consume(body.slot, body.ticket),
                    torch.cuda.stream(self.stream),
                ):
                    try:
                        self.pages.buffer[:length].copy_(
                            self.ring.view(body.slot * SLOT_BYTES, length),
                            non_blocking=True,
                        )
                        self.pages.unpack(req.pages[body.start : end], first, heads)
                    finally:
                        self.stream.synchronize()
            req.progress[body.writer] = end
            if body.final:
                if (
                    body.writer
                    == self.attn_tp_rank * req.prefill_tp // self.attn_tp_size
                ):
                    self._install_aux(req.aux, blobs)
                elif blobs:
                    raise WireError("Unexpected auxiliary writer")
                self.apply_prefill_status(
                    bootstrap_room=body.room,
                    status=KVPoll.Success,
                    prefill_rank=body.writer,
                )

    def _install_aux(self, index, blobs):
        args = self.kv_args
        _check_aux(args, index)
        if list(map(len, blobs)) != list(args.aux_item_lens):
            raise WireError("Invalid SHM aux layout")
        for i, data in enumerate(blobs):
            AuxDataCodec.deserialize_data_to_buffer(args, i, index, data)


class ShmKVSender(CommonKVSender):
    def clear(self):
        with self.kv_mgr.lock:
            # A cancelled sender must not return its pages to the allocator
            # while its packing kernel is still reading them.
            if self.kv_mgr.awaits_dequeued_chunk(self.bootstrap_room):
                self.kv_mgr.stream.synchronize()
            super().clear()


class ShmKVReceiver(CommonKVReceiver):
    def send_metadata(
        self,
        kv_indices,
        aux_index=None,
        state_indices=None,
        decode_prefix_len=None,
        **kwargs,
    ):
        with self.kv_mgr.lock:
            self.kv_mgr.receives[self.bootstrap_room] = Receive(
                secrets.token_bytes(16),
                np.array(kv_indices, dtype=np.int32, copy=True),
                aux_index,
                {},
                self.prefill_info.attn_tp_size,
            )
        super().send_metadata(
            kv_indices, aux_index, state_indices, decode_prefix_len, **kwargs
        )

    def _clear(self):
        with self.kv_mgr.lock:
            self.kv_mgr.receives.pop(self.bootstrap_room, None)
            super()._clear()
