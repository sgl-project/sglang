from __future__ import annotations

import logging
import math
import os
import threading
import time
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


class MoriDrain:
    """Retain the engine's status objects after a bounded wait returns early."""

    def __init__(self, statuses: List[TransferStatus]):
        self._statuses = statuses

    def wait(self) -> bool:
        # A failed entry can precede other entries that are still in flight.
        for status in self._statuses:
            if status.InProgress():
                status.Wait()
        return all(status.Succeeded() for status in self._statuses)


class MoriFailure(Result, frozen=True, kw_only=True):
    drain: Optional[MoriDrain] = None
    # Only an SLA expiry can still lead to a successful drain and abort ACK.
    timed_out: bool = False


class MoriHandle(Handle):
    def __init__(self, result: Result):
        self.result = result


class MoriTransport(Transport):
    """Synchronous batch writes over a Mori IOEngine shared by the workers."""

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
        self._wait_poll_ms = envs.SGLANG_MORI_WAIT_POLL_MS.get()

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
        self,
        remote: MoriRemoteBuffers,
        copies: Sequence[Copy],
        *,
        deadline: Optional[float] = None,
    ) -> List[MoriHandle]:
        """Complete one batch, optionally bounded by the chunk's monotonic deadline."""
        if not copies:
            return []
        # Many layers share one offsets array. Convert it once per batch.
        converted = {}
        lists = []
        for copy in copies:
            key = id(copy.ranges)
            if key not in converted:
                converted[key] = copy.ranges.T.tolist()
            lists.append(converted[key])
        src = [self._registrations[c.src] for c in copies]
        dst = [remote.descs[c.dst] for c in copies]
        src_offsets, dst_offsets, lengths = zip(*lists)
        if deadline is not None and time.monotonic() >= deadline:
            return [
                MoriHandle(
                    MoriFailure(
                        Status.FAILED,
                        reason="KV transfer exceeded SLA before submission",
                        timed_out=True,
                    )
                )
            ]

        uids = [self._engine.allocate_transfer_uid() for _ in copies]
        try:
            statuses = self._engine.batch_write(
                src, src_offsets, dst, dst_offsets, lengths, uids
            )
        except Exception as exc:
            # A partial post can raise before the binding returns its statuses.
            result = MoriFailure(
                Status.FAILED, reason=f"Mori batch write failed: {exc}"
            )
        else:
            result = self._wait_for_batch(statuses, deadline)
        return [MoriHandle(result)]

    def _wait_for_batch(
        self, statuses: List[TransferStatus], deadline: Optional[float]
    ) -> Result:
        try:
            while True:
                timeout_ms = self._wait_poll_ms
                if deadline is not None:
                    remaining = max(0, math.ceil((deadline - time.monotonic()) * 1000))
                    if timeout_ms < 0 or timeout_ms > remaining:
                        timeout_ms = remaining
                rc = self._engine.wait_all(statuses, timeout_ms=timeout_ms)
                if rc == StatusCode.SUCCESS:
                    return _DONE
                if rc != StatusCode.IN_PROGRESS:
                    reason = next(
                        (s.Message() for s in statuses if s.Failed()), str(rc)
                    )
                    return MoriFailure(
                        Status.FAILED,
                        reason=f"KV transfer failed: {reason}",
                        drain=MoriDrain(statuses),
                    )
                if deadline is not None and time.monotonic() >= deadline:
                    return MoriFailure(
                        Status.FAILED,
                        reason="KV transfer exceeded SLA",
                        drain=MoriDrain(statuses),
                        timed_out=True,
                    )
        except Exception as exc:
            return MoriFailure(
                Status.FAILED,
                reason=f"Transfer completion failed: {exc!r}",
                drain=MoriDrain(statuses),
            )

    def status(self, handle: MoriHandle) -> Result:
        return handle.result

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
