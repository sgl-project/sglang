# SPDX-License-Identifier: Apache-2.0
"""One private Mooncake sender per MiniMax PP4 producer.

The producer retains SGLang's readiness, abort, checksum and completion
protocol. After its existing ready fence, a transfer worker borrows a lane
until a synchronous write finishes. Only compact page IDs or address columns
cross the local socket. The child reads GPU source views through HIP IPC,
gathers into its own registered staging, and sends over four matched rails.
Inspired by ROCm/ATOM #3866. No remote peer sees an IPC handle.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import queue
import subprocess
import sys
import threading
from contextlib import contextmanager
from multiprocessing import Pipe
from multiprocessing.connection import Connection

import msgspec
import numpy as np
import torch

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MatchedRailTransferEngine,
)

logger = logging.getLogger(__name__)
_LANES = 8
_SLOT = 64 << 20
_MAX_RANGES = 8192
_TIMEOUT = 300
_BOOT = (
    "from sglang.srt.distributed.device_communicators.pd_send_process import "
    "_child_main; _child_main()"
)


def _export(ptrs, lengths):
    """Export one handle per backing allocation, including suballocation offsets."""
    from .xgmi_transfer_engine import _hip, _HipIpcMemHandle

    hip = _hip()
    handles = {}
    regions = []
    for ptr, length in zip(ptrs, lengths, strict=True):
        ptr, length = int(ptr), int(length)
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        if hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ptr):
            hip.hipGetLastError()
            raise RuntimeError("PD source must be a HIP device allocation")
        if not (base.value <= ptr < ptr + length <= base.value + size.value):
            raise ValueError("PD region exceeds its HIP allocation")
        if base.value not in handles:
            handle = _HipIpcMemHandle()
            if hip.hipIpcGetMemHandle(ctypes.byref(handle), base):
                hip.hipGetLastError()
                raise RuntimeError("Failed to export a PD source allocation")
            handles[base.value] = bytes(handle)
        regions.append((ptr, length, base.value))
    return regions, handles


class _Mappings:
    """Only the child opens these handles. Only idle lanes may change them."""

    def __init__(self, hip):
        self.hip = hip
        self.bases = {}
        self.regions = {}
        self._reindex()

    def register(self, regions, handles):
        from .xgmi_transfer_engine import _HIP_IPC_LAZY_PEER, _HipIpcMemHandle

        for ptr, length, base in regions:
            if ptr in self.regions:
                raise ValueError("PD region is already mapped")
            if base not in self.bases:
                imported = ctypes.c_void_p()
                status = self.hip.hipIpcOpenMemHandle(
                    ctypes.byref(imported),
                    _HipIpcMemHandle.from_buffer_copy(handles[base]),
                    _HIP_IPC_LAZY_PEER,
                )
                if status or not imported.value:
                    raise RuntimeError(f"PD HIP IPC import failed: {status}")
                self.bases[base] = imported.value
            self.regions[ptr] = (length, base)
        self._reindex()

    def _reindex(self):
        starts = sorted(self.regions)
        self.starts = np.asarray(starts, np.uint64)
        self.ends = np.asarray([p + self.regions[p][0] for p in starts], np.uint64)
        if np.any(self.starts[1:] < self.ends[:-1]):
            raise ValueError("Overlapping PD source regions")
        imported = []
        for p in starts:
            _, base = self.regions[p]
            imported.append(self.bases[base] + (p - base))
        self.local = np.asarray(imported, np.uint64)

    def deregister(self, ptrs):
        for ptr in ptrs:
            del self.regions[ptr]
        live = {base for _, base in self.regions.values()}
        for base in self.bases.keys() - live:
            if self.hip.hipIpcCloseMemHandle(self.bases[base]):
                raise RuntimeError("Failed to close PD HIP IPC mapping")
            del self.bases[base]
        self._reindex()

    def translate(self, addresses, lengths):
        indices = np.searchsorted(self.starts, addresses, side="right") - 1
        if np.any(indices < 0) or np.any(lengths == 0):
            raise ValueError("PD source is outside registered views")
        ends = self.ends[indices]
        if np.any(addresses >= ends) or np.any(lengths > ends - addresses):
            raise ValueError("PD source exceeds registered view")
        return self.local[indices] + (addresses - self.starts[indices])


def _batches(src, dst, lengths, capacity=_SLOT):
    """Fit ordered byte ranges into one slot, even for a long merged index run."""
    if not len(src):
        return
    if np.any(lengths > capacity):
        # Large contiguous copies are rare. Split only the oversize rows.
        start = 0
        for i in np.flatnonzero(lengths > capacity):
            yield from _batches(src[start:i], dst[start:i], lengths[start:i], capacity)
            for offset in range(0, int(lengths[i]), capacity):
                yield (
                    src[i : i + 1] + offset,
                    dst[i : i + 1] + offset,
                    np.array([min(capacity, int(lengths[i]) - offset)], np.uint64),
                )
            start = i + 1
        yield from _batches(src[start:], dst[start:], lengths[start:], capacity)
        return
    totals = lengths.cumsum()
    start = 0
    used = 0
    while start < len(src):
        end = min(
            int(totals.searchsorted(used + capacity, side="right")),
            start + _MAX_RANGES,
        )
        yield src[start:end], dst[start:end], lengths[start:end]
        used = int(totals[end - 1])
        start = end


def _columns(values):
    columns = tuple(np.ascontiguousarray(v, dtype=np.uint64) for v in values)
    if (
        len(columns) != 3
        or any(col.ndim != 1 for col in columns)
        or len({len(col) for col in columns}) != 1
    ):
        raise ValueError("Expected three equal-length PD address columns")
    return columns


def _expand(job, src, dst, arrays):
    from sglang.srt.disaggregation.common import head_slice_layout as layout

    source = np.frombuffer(src, dtype=np.int64)
    target = np.frombuffer(dst, dtype=np.int64)
    if source.size != target.size or np.any(source < 0) or np.any(target < 0):
        raise ValueError("Inconsistent PD page indices")
    job = dict(
        job, segments=[layout.HeadSliceSegment(**row) for row in job["segments"]]
    )
    plan = layout.paged_segment_arrays if arrays else layout.paged_segment_addresses
    return _columns(plan(**job, src_page_indices=source, dst_page_indices=target))


def _layer_groups(template, bases, source, target, arrays):
    """Expand page offsets once for each bounded group, in layer-major order."""
    if len(source) != len(target) or len(source) % 8:
        raise ValueError("Malformed PD page columns")
    regions = np.asarray(bases, dtype=np.uint64)
    if regions.ndim != 2 or regions.shape[1] != 2 or not len(regions):
        raise ValueError("Expected paired PD layer bases")
    spans = len(template["segments"]) * len(regions)
    if not 0 < spans <= _MAX_RANGES:
        raise ValueError("Invalid PD page group layout")
    # Each page index is an int64. Bound temporary host descriptors as well
    # as the GPU staging storage, including on long, unchunked prefixes.
    stride = 8 * (_MAX_RANGES // spans)
    for start in range(0, len(source), stride):
        part = slice(start, start + stride)
        src, dst, lengths = _expand(template, source[part], target[part], arrays)
        columns = (
            (regions[:, 0, None] + src).ravel(),
            (regions[:, 1, None] + dst).ravel(),
            np.tile(lengths, len(regions)),
        )
        yield columns, len(lengths)


def _page_runs(packed, remote, sizes, per_layer, offset):
    """A gathered slot is contiguous. Merge only within the same layer MR."""
    starts = np.empty(len(sizes), dtype=bool)
    starts[0] = True
    starts[1:] = remote[1:] != remote[:-1] + sizes[:-1]
    starts[(-offset) % per_layer :: per_layer] = True
    cuts = np.flatnonzero(starts)
    return packed[cuts], remote[cuts], np.add.reduceat(sizes, cuts)


class _Sender:
    """GPU resources live in the child only. No registration of IPC pointers."""

    def __init__(self, hostname, gpu_id, ib_device):
        from .xgmi_transfer_engine import _hip

        self.gpu_id = gpu_id
        torch.cuda.set_device(gpu_id)
        self.hip = _hip()
        self.views = _Mappings(self.hip)
        self.engine = MatchedRailTransferEngine(hostname, gpu_id, ib_device)
        from sglang.srt.environ import envs

        gate = getattr(envs, "SGLANG_M31_PD_DESCRIPTORS", None)
        self.arrays = (
            gate is not None
            and gate.get()
            and getattr(self.engine, "supports_array_writes", False) is True
        )
        self.staging = torch.empty(_SLOT * _LANES, dtype=torch.uint8, device="cuda")
        self.streams = [torch.cuda.Stream(device=gpu_id) for _ in range(_LANES)]
        # Compile both gather variants before publishing the endpoint. Use
        # disjoint spans of slot zero, which has no active transfer yet.
        src = self.staging.data_ptr() + np.arange(16, dtype=np.uint64) * 256
        for size in (128, 127):
            self._gather(0, src, src + 4096, np.full(16, size, dtype=np.uint64))
        self.engine.batch_register([self.staging.data_ptr()], [self.staging.nbytes])

    def close(self):
        torch.cuda.synchronize(self.gpu_id)
        if self.engine.batch_deregister([self.staging.data_ptr()]):
            raise RuntimeError("Failed to release child staging registration")
        self.views.deregister(list(self.views.regions))

    def _gather(self, lane, src, packed, lengths):
        from .xgmi_transfer_engine import (
            _HIP_MEMCPY_D2D,
            _xgmi_scatter_u8_kernel,
            _xgmi_scatter_u64_kernel,
        )

        stream = self.streams[lane]
        # Long merged spans are a better fit for SDMA than a single workgroup.
        if len(src) <= 8:
            for address, target, size in zip(src, packed, lengths, strict=True):
                status = self.hip.hipMemcpyAsync(
                    int(target),
                    int(address),
                    int(size),
                    _HIP_MEMCPY_D2D,
                    stream.cuda_stream,
                )
                if status:
                    raise RuntimeError(f"PD gather HIP copy failed: {status}")
        else:
            with torch.cuda.stream(stream):
                desc = torch.from_numpy(
                    np.stack((src, packed, lengths)).view(np.int64)
                ).to(device=stream.device, non_blocking=True)
                args = (*desc.unbind(), len(src))
                grid = (min(len(src), 1024),)
                if ((src | packed | lengths) & 7).any():
                    _xgmi_scatter_u8_kernel[grid](*args, BLOCK_U8=1024, num_warps=4)
                else:
                    _xgmi_scatter_u64_kernel[grid](*args, BLOCK_U64=1024, num_warps=4)
        # Mooncake consumes these bytes immediately. This is a child lane
        # fence, never a device-wide sync on the producer's compute stream.
        stream.synchronize()

    def write(self, lane, session, columns, *, per_layer=None):
        src, dst, lengths = columns
        mapped = self.views.translate(src, lengths)
        if np.any(dst == 0) or np.any(dst + lengths < dst):
            raise ValueError("Invalid PD destination span")
        # Oversize spans may be split into multiple batches, so their row
        # offsets no longer identify layer boundaries. Keep those unmerged.
        merge = per_layer is not None and not np.any(lengths > _SLOT)
        offset = 0
        for local, remote, sizes in _batches(mapped, dst, lengths):
            packed = sizes.cumsum() - sizes + (self.staging.data_ptr() + lane * _SLOT)
            self._gather(lane, local, packed, sizes)
            if merge:
                packed, remote, sizes = _page_runs(
                    packed, remote, sizes, per_layer, offset
                )
                offset += len(local)
            if self.arrays:
                status = self.engine.write_array_batch(session, packed, remote, sizes)
            else:
                status = self.engine.batch_transfer_sync(
                    session,
                    packed.tolist(),
                    remote.tolist(),
                    sizes.tolist(),
                    TransferIntent.FOREGROUND,
                )
            if status:
                # A failing synchronous Mooncake write may still hold the
                # slot. Never reuse it or report successful completion.
                raise RuntimeError(f"PD staging write failed: {status}")
        return 0

    def dispatch(self, lane, op, args):
        if op == "register":
            return self.views.register(*args)
        if op == "deregister":
            return self.views.deregister(*args)
        if op == "bind":
            return self.engine.bind_peer(*args)
        if op == "probe":
            return self.engine.send_probe(*args)
        if op == "pages":
            session, job, source, target = args
            return self.write(lane, session, _expand(job, source, target, self.arrays))
        if op == "page_group":
            session, template, bases, source, target = args
            for columns, per_layer in _layer_groups(
                template, bases, source, target, self.arrays
            ):
                self.write(lane, session, columns, per_layer=per_layer)
            return 0
        if op == "write":
            session, *columns = args
            return self.write(
                lane, session, _columns(np.frombuffer(x, np.uint64) for x in columns)
            )
        raise ValueError("Unknown PD command")


def _send(conn, value):
    conn.send_bytes(msgspec.msgpack.encode(value))


def _recv(conn):
    return msgspec.msgpack.decode(conn.recv_bytes())


def _child_main():
    from sglang.srt.utils.process import kill_itself_when_parent_died

    kill_itself_when_parent_died()
    if os.getppid() != int(sys.argv[1]):
        raise SystemExit("Prefill exited before PD sender bootstrap")
    channels = [Connection(int(fd)) for fd in sys.argv[2:]]
    sender = _Sender(*_recv(channels[0]))

    def serve(index, channel):
        try:
            torch.cuda.set_device(sender.gpu_id)
            while True:
                op, args = _recv(channel)
                if op == "stop":
                    return
                _send(channel, sender.dispatch(index, op, args))
        except BaseException:
            # A failed transfer might have outstanding DMA. The parent
            # treats EOF as an unsettled write and waits for process exit.
            logger.exception("Fatal error on PD send lane %d", index)
            os._exit(1)

    workers = [
        threading.Thread(target=serve, args=(i, channel), name=f"pd-send-{i}")
        for i, channel in enumerate(channels)
    ]
    _send(channels[0], (sender.engine.session_id, sender.arrays))
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    sender.close()


class ProcessRailTransferEngine(MatchedRailTransferEngine):
    """Matched-rail proxy. Never construct the parent's native rails."""

    supports_process_pages = True

    def __init__(self, hostname, gpu_id, ib_device):
        self.ib_device = ib_device
        self._peer_ranks = {}
        self._admit = threading.Lock()
        self._shutdown = threading.Lock()
        self._available = queue.SimpleQueue()
        pairs = [Pipe() for _ in range(_LANES)]
        self._channels = [pair[0] for pair in pairs]
        fds = [child.fileno() for _, child in pairs]
        try:
            # No fork after HIP initialization and no change to the global
            # multiprocessing method. Only private socket FDs are inherited.
            self._proc = subprocess.Popen(
                [sys.executable, "-c", _BOOT, str(os.getpid()), *map(str, fds)],
                pass_fds=fds,
            )
        finally:
            for _, child in pairs:
                child.close()
        try:
            for channel in self._channels:
                self._available.put(channel)
            first = self._channels[0]
            _send(first, (hostname, gpu_id, ib_device))
            self.session_id, self._arrays = self._reply(first)
        except BaseException:
            self._poison()
            for channel in self._channels:
                channel.close()
            raise
        atexit.register(self.close)
        logger.info(
            "M31 PD sender bound GPU=%s pid=%s lanes=%d staging_MiB=%d arrays=%s",
            gpu_id,
            self._proc.pid,
            _LANES,
            _SLOT * _LANES >> 20,
            self._arrays,
        )

    @property
    def supports_array_writes(self):
        return self._arrays

    def _reply(self, conn):
        if not conn.poll(_TIMEOUT):
            raise TimeoutError("PD sender timed out")
        return _recv(conn)

    def _poison(self):
        with self._shutdown:
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.wait()

    @contextmanager
    def _borrow(self, *, drain):
        # A registration change waits for all older writes. Releasing a lane
        # never takes the admission lock, so no active writer is blocked.
        with self._admit:
            channels = [self._available.get() for _ in range(_LANES if drain else 1)]
        try:
            yield channels[0]
        finally:
            for channel in channels:
                self._available.put(channel)

    def _rpc(self, op, *args, drain=False):
        with self._borrow(drain=drain) as channel:
            if self._proc.poll() is not None:
                raise RuntimeError("PD send process is no longer running")
            try:
                _send(channel, (op, args))
                return self._reply(channel)
            except BaseException:
                # Reap before any caller can release an IPC-backed source.
                self._poison()
                raise

    def close(self):
        with self._borrow(drain=True):
            try:
                if self._proc.poll() is None:
                    for channel in self._channels:
                        _send(channel, ("stop", ()))
                    self._proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self._poison()
            finally:
                for channel in self._channels:
                    channel.close()
                atexit.unregister(self.close)

    def bind_peer(self, session_id, dst_tp_rank, dst_attn_tp_size):
        if (
            not session_id
            or dst_attn_tp_size != 4
            or not isinstance(dst_tp_rank, int)
            or not 0 <= dst_tp_rank < 4
        ):
            raise ValueError("PD sender requires a TP4 decode peer")
        if self._peer_ranks.setdefault(session_id, dst_tp_rank) != dst_tp_rank:
            raise ValueError("Decode session changed TP rank")
        self._rpc("bind", session_id, int(dst_tp_rank), int(dst_attn_tp_size))

    def batch_register(self, ptrs, lengths):
        self._rpc("register", *_export(ptrs, lengths), drain=True)

    def batch_deregister(self, ptrs):
        self._rpc("deregister", list(map(int, ptrs)), drain=True)
        return 0

    def _transfer(self, op, *args):
        try:
            return self._rpc(op, *args)
        except Exception:
            logger.exception("PD sender failed during %s", op)
            return -1

    def batch_transfer_sync(
        self, session_id, buffers, peer_buffer_addresses, lengths, intent=None
    ):
        if intent == TransferIntent.BACKGROUND:
            raise ValueError("The PD sender is reserved for foreground writes")
        return self.write_array_batch(
            session_id, buffers, peer_buffer_addresses, lengths
        )

    def write_array_batch(self, session_id, src, dst, lengths):
        columns = _columns((src, dst, lengths))
        return self._transfer("write", session_id, *(col.tobytes() for col in columns))

    def write_page_batch(self, session_id, job, src_pages, dst_pages):
        return self._transfer(
            "pages",
            session_id,
            job,
            np.asarray(src_pages, np.int64).tobytes(),
            np.asarray(dst_pages, np.int64).tobytes(),
        )

    def write_page_group(self, session_id, jobs, src_pages, dst_pages):
        # The PP main layers use one shared head cut. Send just that geometry
        # and the base pointer pairs, never a layer-sized array of descriptors.
        template = dict(jobs[0], src_base_ptr=0, dst_base_ptr=0)
        for job in jobs:
            if any(
                job[key] != template[key]
                for key in ("src_page_bytes", "dst_page_bytes", "segments")
            ):
                raise ValueError("Incompatible PD layer layouts")
        return self._transfer(
            "page_group",
            session_id,
            template,
            [(job["src_base_ptr"], job["dst_base_ptr"]) for job in jobs],
            np.asarray(src_pages, np.int64).tobytes(),
            np.asarray(dst_pages, np.int64).tobytes(),
        )

    def send_probe(self, peer_session_id):
        return self._transfer("probe", peer_session_id)
