from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np
from mori.cpp import TransferStatus
from mori.io import (
    BackendType,
    EngineDesc,
    IOEngine,
    IOEngineConfig,
    MemoryDesc,
    MemoryLocationType,
    PollCqMode,
    RdmaBackendConfig,
    StatusCode,
)

from sglang.srt.disaggregation.mori.buffers import MoriBufferDesc
from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.environ import envs
from sglang.srt.utils.common import run_with_deadline

logger = logging.getLogger(__name__)

_DONE = Result(Status.DONE)
_PENDING = Result(Status.PENDING)


class MoriRemoteBuffers(RemoteBuffers):
    def __init__(self, engine_key: str, descs: Dict[BufferKey, Optional[MemoryDesc]]):
        # The peer engine this import registered, released by release_remote().
        self.engine_key = engine_key
        # Mori addresses a peer write by the peer's MemoryDesc and an offset in it.
        self.descs = descs
        self.released = False


class _RemoteEngine:
    """A peer engine registered with the local IOEngine, and how many live
    imports use it."""

    def __init__(self, packed: bytes, desc: EngineDesc):
        self.packed = packed
        self.desc = desc
        self.imports = 0


class MoriHandle(Handle):
    def __init__(self, transfer_status: TransferStatus):
        self.transfer_status = transfer_status


class _ConvertedRanges(threading.local):
    # The ranges array this thread last converted for batch_write, a copy of its
    # values to catch an in-place change, and the converted lists.
    ranges: Optional[np.ndarray] = None
    snapshot: Optional[np.ndarray] = None
    lists: Optional[List[List[int]]] = None


class MoriTransport(Transport):
    """Transport over a Mori IOEngine made by create().

    write() and write_all() post without waiting and status() does not block;
    wait_all() and wait() block in the engine.
    """

    def __init__(self, *, engine):
        # One engine per KVManager, owned here: close() drops it.
        self._engine = engine
        self._engine_desc = engine.get_engine_desc()
        # The MemoryDesc each key is registered with; None for a zero-length key.
        self._registrations: Dict[BufferKey, Optional[MemoryDesc]] = {}
        # Peer engines registered by import_buffers(), by engine key. Imports
        # come from the control thread; release_remote() may come from others.
        self._remote_engines: Dict[str, _RemoteEngine] = {}
        self._remote_lock = threading.Lock()
        # The protocol writes one ranges array to every layer, and Mori offsets
        # are relative to each buffer, so the lists converted from it are reused.
        self._converted = _ConvertedRanges()

    @classmethod
    def create(
        cls, *, engine_key: str, host: str, ib_device: str, init_timeout_s: float
    ) -> MoriTransport:
        if ib_device:
            os.environ["MORI_RDMA_DEVICES"] = ib_device

        config = IOEngineConfig(host=host, port=0)

        engine = run_with_deadline(
            lambda: IOEngine(engine_key, config),
            timeout_s=init_timeout_s,
            what=f"Mori IOEngine({engine_key!r}, host={host!r})",
        )
        poll_mode = PollCqMode.POLLING

        qp_per_transfer = envs.SGLANG_MORI_QP_PER_TRANSFER.get()
        post_batch_size = envs.SGLANG_MORI_POST_BATCH_SIZE.get()
        num_worker_threads = envs.SGLANG_MORI_NUM_WORKERS.get()

        rdma_cfg = RdmaBackendConfig(
            qp_per_transfer,
            post_batch_size,
            num_worker_threads,
            poll_mode,
            False,
        )
        engine.create_backend(BackendType.RDMA, rdma_cfg)
        actual_port = engine.get_engine_desc().port
        assert actual_port > 0, f"Failed to bind port for engine {engine_key}"
        logger.debug(
            "Initialized Mori IOEngine %s at %s:%s (qp_per_transfer=%s, workers=%s, poll_mode=%s)",
            engine_key,
            host,
            actual_port,
            qp_per_transfer,
            num_worker_threads,
            poll_mode.name,
        )
        return cls(engine=engine)

    @property
    def engine_key(self) -> str:
        return self._engine_desc.key

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        """Register one engine region per key: the registration message carries
        a MemoryDesc for every buffer."""
        if length == 0:
            # Elided DSA index-K; ibv_reg_mr would abort on size 0.
            # Keep the slot so descs stay index-aligned.
            self._registrations[key] = None
            return
        self._registrations[key] = self._engine.register_memory(
            ptr,
            length,
            device,
            MemoryLocationType.CPU if device < 0 else MemoryLocationType.GPU,
        )

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        descs = [
            self._registrations.pop(key) for key in keys if key in self._registrations
        ]
        for desc in descs:
            if desc is not None:
                self._engine.deregister_memory(desc)

    def export_buffers(self, keys: Sequence[BufferKey]) -> MoriBufferDesc:
        """This engine and the packed MemoryDesc of each key; None for a
        zero-length key."""
        descs = [self._registrations[key] for key in keys]
        return MoriBufferDesc(
            engine_key=self.engine_key,
            engine_desc=self._engine_desc.pack(),
            mem_descs=[None if desc is None else desc.pack() for desc in descs],
        )

    def import_buffers(
        self, desc: MoriBufferDesc, keys: Sequence[BufferKey]
    ) -> MoriRemoteBuffers:
        """Register the peer engine on its first import. Later imports of the
        same engine share that registration, which release_remote() drops
        only with the last of them, so a re-registered decode's queued rooms
        keep writing through the engine their import set up."""
        # Unpack everything before touching the engine, so a corrupt descriptor
        # leaves no remote engine behind.
        engine_desc = EngineDesc.unpack(desc.engine_desc)
        descs = {
            key: None if blob is None else MemoryDesc.unpack(blob)
            for key, blob in zip(keys, desc.mem_descs, strict=True)
        }
        with self._remote_lock:
            remote_engine = self._remote_engines.get(desc.engine_key)
            if remote_engine is None:
                self._engine.register_remote_engine(engine_desc)
                remote_engine = _RemoteEngine(desc.engine_desc, engine_desc)
                self._remote_engines[desc.engine_key] = remote_engine
            elif remote_engine.packed != desc.engine_desc:
                raise ValueError(
                    f"Mori engine {desc.engine_key!r} was imported again with a "
                    "different EngineDesc"
                )
            remote_engine.imports += 1
        return MoriRemoteBuffers(engine_key=desc.engine_key, descs=descs)

    def release_remote(self, remote: MoriRemoteBuffers) -> None:
        """Deregister the peer engine once no import of it is left."""
        with self._remote_lock:
            if remote.released:
                raise ValueError(f"Mori import of {remote.engine_key!r} released twice")
            remote_engine = self._remote_engines[remote.engine_key]
            if remote_engine.imports == 1:
                self._engine.deregister_remote_engine(remote_engine.desc)
                del self._remote_engines[remote.engine_key]
            remote_engine.imports -= 1
            remote.released = True

    def write(
        self,
        remote: MoriRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> MoriHandle:
        return self.write_all(
            remote=remote, copies=[Copy(src=src, dst=dst, ranges=ranges)]
        )[0]

    def write_all(
        self, remote: MoriRemoteBuffers, copies: Sequence[Copy]
    ) -> List[MoriHandle]:
        """Post the copies in one batch_write, with a transfer uid and a handle
        per copy."""
        uids = [self._engine.allocate_transfer_uid() for _ in copies]
        lists = [self._batch_lists(c.ranges) for c in copies]
        statuses = self._engine.batch_write(
            [self._registrations[c.src] for c in copies],
            [src_offsets for src_offsets, _, _ in lists],
            [remote.descs[c.dst] for c in copies],
            [dst_offsets for _, dst_offsets, _ in lists],
            [lengths for _, _, lengths in lists],
            uids,
        )
        return [MoriHandle(status) for status in statuses]

    def _batch_lists(self, ranges: np.ndarray) -> List[List[int]]:
        """ranges.T.tolist(), reusing this thread's last conversion when the same
        array comes back unchanged."""
        converted = self._converted
        if converted.ranges is not ranges or not np.array_equal(
            ranges, converted.snapshot
        ):
            converted.ranges = ranges
            converted.snapshot = ranges.copy()
            converted.lists = ranges.T.tolist()
        return converted.lists

    def status(self, handle: MoriHandle) -> Result:
        status = handle.transfer_status
        if status.InProgress():
            return _PENDING
        if status.Failed():
            return Result(
                Status.FAILED, reason=f"KV transfer failed: {status.Message()}"
            )
        return _DONE

    def wait_all(self, handles: Sequence[MoriHandle], *, timeout_ms: int) -> Result:
        """Block up to timeout_ms for every handle to settle. As with
        status_all(), FAILED can leave other handles PENDING."""
        statuses = [handle.transfer_status for handle in handles]
        rc = self._engine.wait_all(statuses, timeout_ms=timeout_ms)
        if rc == StatusCode.IN_PROGRESS:
            return _PENDING
        if rc == StatusCode.SUCCESS:
            return _DONE
        return Result(
            Status.FAILED, reason=self._collect_transfer_failure_reason(statuses)
        )

    @staticmethod
    def _collect_transfer_failure_reason(statuses: List[TransferStatus]) -> str:
        for status in statuses:
            if status.Failed():
                return f"KV transfer failed: {status.Message()}"
        return "KV transfer failed due to unknown reason"

    def wait(self, handles: Sequence[MoriHandle]) -> None:
        """Block until no handle is PENDING."""
        for handle in handles:
            if handle.transfer_status.InProgress():
                handle.transfer_status.Wait()

    def close(self) -> None:
        try:
            for desc in self._registrations.values():
                if desc is None:
                    continue
                try:
                    self._engine.deregister_memory(desc)
                except Exception:
                    pass
        finally:
            self._registrations.clear()
            self._remote_engines.clear()
            self._engine = None
