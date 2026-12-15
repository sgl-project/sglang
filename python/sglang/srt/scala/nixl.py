# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA's canonical-memory integration with native NIXL PD disaggregation."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.buffers import BufferKind, NixlBufferKey
from sglang.srt.disaggregation.nixl.conn import (
    NIXL_ERR_SETTLE_TIMEOUT_S,
    NixlKVManager,
)
from sglang.srt.disaggregation.nixl.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.nixl.transport import NixlHandle, NixlTransport
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule
from sglang.srt.scala.state import get_runtime
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import KVArgs
    from sglang.srt.disaggregation.common.utils import TransferKVChunk
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.server_args import ServerArgs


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
        # The native manager is shared; each transfer worker tracks its own reads.
        self._source_reads = threading.local()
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

    def _prepare_payload_xfer(self, peer_info: KVArgsRegisterInfo):
        if peer_info.decode_tp_size != self.attn_tp_size:
            raise ValueError("SCALA PD requires matching prefill/decode TP")
        if len(set(peer_info.dst_kv_mem_kinds)) != 1:
            raise ValueError("SCALA PD requires one memory kind for decode state")
        return super()._prepare_payload_xfer(peer_info)

    def init_engine(self):
        super().init_engine()
        self.transport.on_post = self._track_source_read

    def _peer_buffer_devices(self, decode_kv_args: KVArgsRegisterInfo, keys):
        devices = super()._peer_buffer_devices(decode_kv_args, keys)
        # A SCALA decode keeps recurrent state in host memory with its KV.
        if set(decode_kv_args.dst_kv_mem_kinds) == {"DRAM"}:
            for state_keys in keys.state:
                devices.update(dict.fromkeys(state_keys, -1))
        return devices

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
        if failure is not None and not getattr(self._source_reads, "in_worker", False):
            raise failure

    def check_status(self, bootstrap_room: int) -> KVPoll:
        self._raise_if_retirement_unproven()
        status = super().check_status(bootstrap_room)
        if not getattr(self._source_reads, "in_worker", False):
            pending = self._room_completions(bootstrap_room)
            for completion in pending:
                if completion.done():
                    completion.result()  # Unproven retirement must fail-stop.
            if pending and status in (KVPoll.Success, KVPoll.Failed):
                return KVPoll.Transferring
        return status

    def update_status(self, bootstrap_room: int, status: KVPoll):
        super().update_status(bootstrap_room, status)
        if status == KVPoll.Failed and not getattr(
            self._source_reads, "in_worker", False
        ):
            # Native abort paths may release pages immediately after this call.
            # Publish Failed first so workers skip queued chunks, then retire
            # all reads before allowing exceptional cleanup to proceed.
            for completion in self._room_completions(bootstrap_room):
                completion.result()
            self._raise_if_retirement_unproven()

    def _dcp_chunk_tokens(self) -> int:
        chunk = get_schedule().chunked_prefill_size
        if chunk is None or chunk <= 0:
            return 0
        return ceil_align(chunk, self.kv_args.page_size)

    def _init_dcp_pack_buffers_once(
        self, dcp_size: int, *, include_draft: bool = False
    ) -> None:
        if self._dcp_pack_buffers is not None:
            return
        # DCP1 -> DCP N rows are packed from canonical DRAM into pinned host
        # buffers (_pack_dcp_rows), so there is no HBM pack buffer: the empty
        # list makes the worker pass pack_buffer=None. The token bound makes
        # the sender cut a send into segments one packing buffer can hold.
        self._dcp_pack_buffers = []
        self._dcp_pack_max_tokens = self._dcp_chunk_tokens() or None

    def _pack_dcp_rank_once(
        self,
        pack_buffer,
        dst_info: KVArgsRegisterInfo,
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
        rank = dst_info.dst_dcp_rank
        if rank in packed_source_by_dcp_rank:
            return packed_source_by_dcp_rank[rank]
        if src_token_indices.size == 0:
            packed_source_by_dcp_rank[rank] = None
            return None
        num_target = len(self.kv_args.kv_data_ptrs) - self.kv_args.num_draft_entries
        packed = self._pack_dcp_rows(
            self.kv_args.kv_data_ptrs[:num_target],
            dst_info.dcp_token_item_lens[:num_target],
            src_token_indices,
        )
        packed_source_by_dcp_rank[rank] = packed
        return packed

    def _pack_dcp_rows(self, src_ptrs, item_lens, indices):
        if getattr(self._source_reads, "retirement_failed", False):
            raise RuntimeError("Cannot pack after unproven retirement of source reads")
        capacity = self._dcp_chunk_tokens()
        if capacity <= 0:
            capacity = max(
                length // item
                for length, item in zip(self.kv_args.kv_data_lens, item_lens)
            )
        capacity = ceil_align(capacity, self.kv_args.page_size)
        rows = len(indices)
        if rows > capacity:
            raise RuntimeError(
                "SCALA DCP chunk exceeds registered Grace buffer capacity"
            )
        if not hasattr(self._source_reads, "packed_buffers"):
            self._source_reads.packed_buffers = []
        cursor = getattr(self._source_reads, "packed_cursor", 0)
        if cursor == len(self._source_reads.packed_buffers):
            # Allocate/register once per worker/rank slot in Grace. Keeping
            # these buffers alive preserves registered addresses across chunks.
            buffers = [
                torch.empty(
                    (capacity, item), dtype=torch.uint8, device="cpu", pin_memory=True
                )
                for item in item_lens
            ]
            with self._pending_lock:
                for tensor in buffers:
                    key = NixlBufferKey(BufferKind.STAGING, len(self._staging_keys))
                    self.transport.register(key, tensor.data_ptr(), tensor.nbytes, -1)
                    self._staging_keys[tensor.data_ptr()] = key
            self._source_reads.packed_buffers.append(buffers)
        buffers = self._source_reads.packed_buffers[cursor]
        # Reserve a distinct slot for every DCP rank before posting any read.
        # The worker resets the cursor only after the whole chunk retires.
        self._source_reads.packed_cursor = cursor + 1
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
        if not hasattr(self._source_reads, "handles"):
            self._source_reads.handles = []
        self._source_reads.handles.append(handle)
        if handle.result is not None:
            # NIXL may have started the read before rejecting the post, so
            # the handle stays tracked and its retirement wait is bounded.
            self._source_reads.post_rejected = True

    def _finish_transfer(self, kv_chunk: TransferKVChunk) -> None:
        key = id(kv_chunk)
        with self._pending_lock:
            _, completion = self._pending_transfers[key]
        handles = getattr(self._source_reads, "handles", [])
        try:
            self._retire_source_reads(handles)
        except Exception as e:
            # Unproven retirement must fail-stop the sender, rather than
            # return to native request cleanup while readers may be live.
            self._source_reads.retirement_failed = True
            if self._retirement_failure is None:
                self._retirement_failure = e
            completion.set_exception(e)
        else:
            self._source_reads.packed_cursor = 0
            completion.set_result(None)
            with self._pending_lock:
                self._pending_transfers.pop(key)
        finally:
            self._source_reads.handles = []
            self._source_reads.post_rejected = False

    def _retire_source_reads(self, handles) -> None:
        pending = list(handles)
        # A rejected post may never report a terminal state, so bound its wait
        # the way the native worker bounds a broken batch.
        deadline = (
            time.monotonic() + NIXL_ERR_SETTLE_TIMEOUT_S
            if getattr(self._source_reads, "post_rejected", False)
            else None
        )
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
