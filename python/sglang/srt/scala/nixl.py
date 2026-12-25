# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA's canonical-memory integration with native NIXL PD disaggregation."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.buffers import (
    BufferKind,
    NixlBufferKey,
    buffer_devices,
)
from sglang.srt.disaggregation.nixl.conn import (
    NIXL_ERR_SETTLE_TIMEOUT_S,
    NixlKVManager,
)
from sglang.srt.disaggregation.nixl.peer import NixlPeer
from sglang.srt.disaggregation.nixl.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.nixl.transport import NixlHandle, NixlTransport
from sglang.srt.disaggregation.transport.base import Status
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens
from sglang.srt.scala.state import get_runtime
from sglang.srt.utils.common import ceil_align, ceil_div

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import KVArgs
    from sglang.srt.disaggregation.common.utils import TransferKVChunk
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.server_args import ServerArgs


class _SourceReads(threading.local):
    """Each transfer worker owns its posted reads and registered rank buffers."""

    def __init__(self) -> None:
        self.in_worker = False
        self.handles: list[NixlHandle] = []
        self.retirement_failed = False
        self.packed_buffers: dict[tuple[int, int], list[torch.Tensor]] = {}


class ScalaNixlTransport(NixlTransport):
    """Reports every posted transfer, so its read of canonical memory can be
    proven retired before the pages are released."""

    on_post = None

    def _post(self, xfer) -> NixlHandle:
        handle = super()._post(xfer)
        if self.on_post is not None:
            self.on_post(handle)
        return handle

    def read_retired(self, handle: NixlHandle) -> bool:
        # status() reports a rejected post as final without asking NIXL, which
        # may have started the read before rejecting it.
        return self._agent.check_xfer_state(handle.xfer) in ("DONE", "ERR")


class ScalaNixlKVManager(NixlKVManager):
    """NIXL transfers from SCALA prefill to native or SCALA decode."""

    state_mem_kind = "DRAM"
    transport_class = ScalaNixlTransport

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: bool = False,
    ):
        if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            # The staging path puts a chunk back on its queue, and the
            # completion table below assumes one dequeue per chunk.
            raise ValueError("SCALA PD does not support HBM transfer staging")
        self.engine = get_runtime()
        if self.engine is None:
            raise RuntimeError("SCALA PD requires an installed SCALA runtime")
        self.engine.pd_enabled = True
        self._source_reads = _SourceReads()
        self._pending_transfers: dict[int, tuple[int, Future]] = {}
        self._pending_lock = threading.Lock()
        # Native request release logs and drops a sender abort error, so the
        # first unproven retirement is kept here and raised for every room.
        self._retirement_failure: Exception | None = None
        args.kv_data_mem_kinds = ["DRAM"] * len(args.kv_data_ptrs)
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

    def _prepared_state_component_indices(self, backend: str) -> frozenset[int]:
        # The prepared plan addresses the source state as VRAM; canonical
        # state is DRAM and goes through _send_mamba_state.
        return frozenset()

    def _on_register(self, registration: KVArgsRegisterInfo) -> None:
        # Both wire formats carry KV memory kinds but assume GPU state. A
        # SCALA decode keeps recurrent state on the host with its KV. Restore
        # that mapping before native duplicate detection and peer import.
        layout = registration.layout
        if registration.keys.state and set(layout.kv_mem_kinds) == {"DRAM"}:
            devices = buffer_devices(
                keys=registration.keys,
                kv_mem_kinds=layout.kv_mem_kinds,
                gpu_id=registration.gpu_id,
                has_staging=registration.has_staging,
                state_mem_kind="DRAM",
            )
            registration = msgspec.structs.replace(
                registration,
                desc=msgspec.structs.replace(registration.desc, devices=devices),
            )
        super()._on_register(registration)

    def _prepare_payload_xfer(self, peer: NixlPeer) -> NixlPeer:
        if peer.layout.attn_tp_size != self.attn_tp_size:
            raise ValueError("SCALA PD requires matching prefill/decode TP")
        if len(set(peer.layout.kv_mem_kinds)) != 1:
            raise ValueError("SCALA PD requires one memory kind for decode state")
        return super()._prepare_payload_xfer(peer)

    def init_engine(self):
        super().init_engine()
        self.transport.on_post = self._track_source_read

    def _enqueue_transfer_chunk(self, kv_chunk: TransferKVChunk, shard_idx: int):
        self._raise_if_retirement_unproven()
        # Native result processing has resolved forward completion, including
        # SCALA's D2H join. Keep native asynchronous submission and ownership.
        completion = Future()
        key = id(kv_chunk)
        with self._pending_lock:
            self._pending_transfers[key] = (kv_chunk.room, completion)
        try:
            super()._enqueue_transfer_chunk(kv_chunk, shard_idx)
        except BaseException:
            with self._pending_lock:
                self._pending_transfers.pop(key)
            raise

    def transfer_worker(self, queue, staging_buffer=None, worker_index=0):
        self._source_reads.in_worker = True
        try:
            return super().transfer_worker(queue, staging_buffer, worker_index)
        finally:
            self._source_reads.in_worker = False

    def _room_completions(self, room: int) -> list[Future]:
        with self._pending_lock:
            return [
                completion
                for pending_room, completion in self._pending_transfers.values()
                if pending_room == room
            ]

    def _raise_if_retirement_unproven(self) -> None:
        failure = self._retirement_failure
        # Transfer workers are exempt: they still have queued chunks to drain.
        if failure is not None and not self._source_reads.in_worker:
            raise failure

    def check_status(self, bootstrap_room: int) -> KVPoll:
        self._raise_if_retirement_unproven()
        status = super().check_status(bootstrap_room)
        if not self._source_reads.in_worker:
            pending = self._room_completions(bootstrap_room)
            for completion in pending:
                if completion.done():
                    completion.result()  # Unproven retirement must fail-stop.
            if pending and status in (KVPoll.Success, KVPoll.Failed):
                return KVPoll.Transferring
        return status

    def update_status(self, bootstrap_room: int, status: KVPoll):
        super().update_status(bootstrap_room, status)
        if status == KVPoll.Failed and not self._source_reads.in_worker:
            # Native abort paths may release pages immediately after this call.
            # Publish Failed first so workers skip queued chunks, then retire
            # all reads before allowing exceptional cleanup to proceed.
            for completion in self._room_completions(bootstrap_room):
                completion.result()
            self._raise_if_retirement_unproven()

    def _init_dcp_pack_buffers_once(
        self, dcp_size: int, *, include_draft: bool = False
    ) -> None:
        if self._dcp_pack_buffers is not None:
            return
        # Use the native worker's page-aligned windows. An empty list skips
        # HBM packing because SCALA gathers from DRAM into pinned host buffers.
        max_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        self._dcp_pack_max_tokens = ceil_align(max_tokens, self.kv_args.page_size)
        self._dcp_pack_buffers = []

    def _pack_dcp_rank_once(
        self,
        pack_buffer,
        peer: NixlPeer,
        src_token_indices,
        packed_source_by_dcp_rank,
    ):
        # DCP1 -> DCP N selects every Nth canonical row for each rank. Native
        # grouping requires both source and destination to be contiguous, so
        # these strided rows produce tiny descriptors. This was much slower
        # from Grace DRAM than native HBM in our TP2/DCP2 run. A CPU gather
        # lets NIXL send contiguous runs while preserving native destination
        # indices and avoiding HBM staging. Matching-DCP/page transfers keep
        # the direct canonical path.
        rank = peer.layout.dcp_rank
        if rank in packed_source_by_dcp_rank:
            return packed_source_by_dcp_rank[rank]
        if src_token_indices.size == 0:
            packed_source_by_dcp_rank[rank] = None
            return None
        packed = self._pack_dcp_rows(peer, src_token_indices)
        packed_source_by_dcp_rank[rank] = packed
        return packed

    def _pack_dcp_rows(self, peer: NixlPeer, indices):
        if self._source_reads.retirement_failed:
            raise RuntimeError("Cannot pack after unproven retirement of source reads")
        # A rank owns at most ceil(window / DCP size) rows. Keep distinct
        # registrations for different decode widths so no buffer ever grows.
        assert self._dcp_pack_max_tokens is not None
        slot = (peer.layout.dcp_size, peer.layout.dcp_rank)
        capacity = ceil_div(self._dcp_pack_max_tokens, peer.layout.dcp_size)
        rows = len(indices)
        if rows > capacity:
            raise RuntimeError(
                "SCALA DCP chunk exceeds registered Grace buffer capacity"
            )
        # Native _send_kvcache_dcp_windows waits for every write before the
        # next window repacks a rank. On failure it exits the loop, and
        # _finish_transfer must retire all posted reads before the next chunk.
        num_target = len(self.kv_args.kv_data_ptrs) - self.kv_args.num_draft_entries
        src_ptrs = self.kv_args.kv_data_ptrs[:num_target]
        item_lens = peer.dcp_token_item_lens[:num_target]
        buffers = self._source_reads.packed_buffers.get(slot)
        if buffers is None:
            buffers = [
                torch.empty(
                    (capacity, item), dtype=torch.uint8, device="cpu", pin_memory=True
                )
                for item in item_lens
            ]
            with self._pending_lock:
                for tensor in buffers:
                    key = NixlBufferKey(
                        BufferKind.STAGING, next(self._staging_key_indices)
                    )
                    self.transport.register(key, tensor.data_ptr(), tensor.nbytes, -1)
                    self._staging_keys[tensor.data_ptr()] = key
            self._source_reads.packed_buffers[slot] = buffers
        hosts = {
            tensor.data_ptr(): tensor
            for family in self.engine.families
            for geometry in family.tensors
            for tensor in geometry.host_tensors
        }
        selection = torch.as_tensor(indices, dtype=torch.int64)
        for ptr, item, buffer in zip(src_ptrs, item_lens, buffers):
            source = hosts[ptr].view(torch.uint8).reshape(-1, item)
            torch.index_select(source, 0, selection, out=buffer[:rows])
        return [tensor.data_ptr() for tensor in buffers], np.arange(
            rows, dtype=np.int32
        )

    def _dcp_pack_sources(self, pack_buffer, packed_ptrs):
        return [(self._staging_keys[ptr], 0) for ptr in packed_ptrs]

    def _track_source_read(self, handle: NixlHandle) -> None:
        self._source_reads.handles.append(handle)

    def _finish_transfer(self, kv_chunk: TransferKVChunk) -> None:
        key = id(kv_chunk)
        with self._pending_lock:
            _, completion = self._pending_transfers[key]
        try:
            self._retire_source_reads(self._source_reads.handles)
        except Exception as e:
            # Unproven retirement must fail-stop the sender, rather than
            # return to native request cleanup while readers may be live.
            self._source_reads.retirement_failed = True
            if self._retirement_failure is None:
                self._retirement_failure = e
            completion.set_exception(e)
        else:
            completion.set_result(None)
            with self._pending_lock:
                self._pending_transfers.pop(key)
        finally:
            self._source_reads.handles.clear()

    def _retire_source_reads(self, handles: list[NixlHandle]) -> None:
        pending = []
        deadline = None
        for handle in handles:
            # DONE from a window barrier already proves retirement. A rejected
            # post or failed poll can leave this read and its siblings live.
            if handle.result is not None:
                if handle.result.status is Status.DONE:
                    continue
                if deadline is None:
                    deadline = time.monotonic() + NIXL_ERR_SETTLE_TIMEOUT_S
            pending.append(handle)
        while pending:
            pending = [
                handle for handle in pending if not self.transport.read_retired(handle)
            ]
            if pending:
                if deadline is not None and time.monotonic() >= deadline:
                    raise RuntimeError(
                        "SCALA PD could not prove retirement of source reads"
                    )
                time.sleep(0)
