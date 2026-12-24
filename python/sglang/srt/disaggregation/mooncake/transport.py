from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import msgspec
import numpy as np

from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.environ import envs

# Adapted from sgl-project/sglang #60098. A native call costs a packed
# length column, so small writes retain the classic list binding.
MIN_ARRAY_DESCRIPTORS = 64


class Registration(msgspec.Struct, frozen=True):
    key: BufferKey
    ptr: int
    length: int
    # GPU index, or -1 for page-locked host memory.
    device: int


class MooncakeRemoteBuffers(RemoteBuffers):
    def __init__(self, session_id: str, bases: Dict[BufferKey, int]):
        self.session_id = session_id
        # Mooncake addresses a peer write by its absolute target address.
        self.bases = bases


class MooncakeHandle(Handle):
    def __init__(self, result: Result):
        self.result = result


class MooncakeTransport(Transport):
    """Transport over the process-wide Mooncake engine (or its Ascend subclass).

    write() and write_all() block until the synchronous write returns, then report
    DONE or FAILED; the binding's async batch status call (v0.3.13.post1) also
    blocks. A timeout can leave transfers running after FAILED, for T_err of
    about 5 s (ADR #44186). The protocol's worker threads supply concurrency.
    """

    def __init__(self, *, engine):
        # Shared with HiCache, the encoder and elastic EP: close() never destroys it.
        self._engine = engine
        # (ptr, length) each key is registered with. Keys sharing a region share
        # one engine registration: double registration fails in the engine.
        self._registrations: Dict[BufferKey, Tuple[int, int]] = {}

    @property
    def session_id(self) -> str:
        return self._engine.get_session_id()

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(self, registrations: Sequence[Registration]) -> None:
        """Register in one batch_register call: Ascend's MemFabric merges
        overlapping 2 MiB aligned ranges only within one batch."""
        self.deregister(
            [
                r.key
                for r in registrations
                if self._registrations.get(r.key, (r.ptr, r.length))
                != (r.ptr, r.length)
            ]
        )
        registered_regions = set(self._registrations.values())
        new_regions = []
        for r in registrations:
            if r.length == 0:
                # Elided DSA index-K layers keep a 0-row buffer for alignment;
                # the engine rejects zero-length regions and nothing writes them.
                continue
            region = (r.ptr, r.length)
            if region not in registered_regions:
                registered_regions.add(region)
                new_regions.append(region)
            self._registrations[r.key] = region
        if new_regions:
            ptrs, lens = zip(*new_regions)
            self._engine.batch_register(list(ptrs), list(lens))

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys."""
        released_regions = {
            self._registrations.pop(key) for key in keys if key in self._registrations
        }
        unused_regions = released_regions - set(self._registrations.values())
        if unused_regions:
            self._engine.batch_deregister([ptr for ptr, _ in unused_regions])

    def import_registration(
        self, *, session_id: str, bases: Dict[BufferKey, int]
    ) -> MooncakeRemoteBuffers:
        """Import the current registration fields; the first write triggers
        the engine handshake with this session."""
        return MooncakeRemoteBuffers(session_id=session_id, bases=bases)

    def write(
        self,
        remote: MooncakeRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> MooncakeHandle:
        return self.write_all(remote, [Copy(src=src, dst=dst, ranges=ranges)])[0]

    def write_all(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> List[MooncakeHandle]:
        """Copy all ranges in one blocking batch and return its result handle.
        An empty copy list returns no handles."""
        if not copies:
            return []
        if envs.SGLANG_M31_PD_DESCRIPTORS.get() and not hasattr(
            self._engine, "batch_transfer_sync_np"
        ):
            ret = self._write_batch(remote, copies)
        else:
            ret = self._write_legacy_batch(remote, copies)
        if ret == 0:
            return [MooncakeHandle(Result(Status.DONE))]
        # A timeout can return -1 while the batch still accesses memory.
        return [
            MooncakeHandle(
                Result(Status.FAILED, reason=f"batch_transfer_sync returned {ret}")
            )
        ]

    def _write_legacy_batch(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> int:
        # uint64: XPU pointers can set bit 63.
        src_addrs = [
            np.uint64(self._registrations[c.src][0]) + c.ranges[:, 0] for c in copies
        ]
        dst_addrs = [np.uint64(remote.bases[c.dst]) + c.ranges[:, 1] for c in copies]
        lengths = [c.ranges[:, 2] for c in copies]
        if hasattr(self._engine, "batch_transfer_sync_np"):
            return self._engine.batch_transfer_sync_np(
                remote.session_id,
                np.concatenate(src_addrs).astype(np.uint64, copy=False),
                np.concatenate(dst_addrs).astype(np.uint64, copy=False),
                np.concatenate(lengths).astype(np.uint64, copy=False),
                TransferIntent.FOREGROUND,
            )
        else:
            return self._engine.batch_transfer_sync(
                remote.session_id,
                np.concatenate(src_addrs).tolist(),
                np.concatenate(dst_addrs).tolist(),
                np.concatenate(lengths).tolist(),
                # Decode waits on every PD write, so all of them ride the foreground lane.
                TransferIntent.FOREGROUND,
            )

    def _write_batch(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> int:
        # Keep pointer arithmetic unsigned: XPU addresses can set bit 63.
        ranges = copies[0].ranges
        repeats = 1
        if len(copies) == 1:
            entry = copies[0]
            src = np.uint64(self._registrations[entry.src][0]) + ranges[:, 0]
            dst = np.uint64(remote.bases[entry.dst]) + ranges[:, 1]
            lengths = ranges[:, 2]
        else:
            src_bases = np.asarray(
                [self._registrations[c.src][0] for c in copies], dtype=np.uint64
            )
            dst_bases = np.asarray(
                [remote.bases[c.dst] for c in copies], dtype=np.uint64
            )
            if all(c.ranges is ranges for c in copies):
                # Expand the shared runs in layer-major order.
                src = (src_bases[:, None] + ranges[:, 0]).ravel()
                dst = (dst_bases[:, None] + ranges[:, 1]).ravel()
                lengths = ranges[:, 2]
                repeats = len(copies)
            else:
                # Mixed page spaces may have different numbers of runs.
                counts = [len(c.ranges) for c in copies]
                rows = np.concatenate([c.ranges for c in copies])
                src = np.repeat(src_bases, counts) + rows[:, 0]
                dst = np.repeat(dst_bases, counts) + rows[:, 1]
                lengths = rows[:, 2]

        if (
            src.size >= MIN_ARRAY_DESCRIPTORS
            and getattr(self._engine, "supports_array_writes", False) is True
        ):
            # Address sums are contiguous. Pack the strided length column once.
            packed = np.tile(lengths, repeats) if repeats > 1 else lengths.copy()
            return self._engine.write_array_batch(remote.session_id, src, dst, packed)

        return self._engine.batch_transfer_sync(
            remote.session_id,
            src.tolist(),
            dst.tolist(),
            lengths.tolist() * repeats if repeats > 1 else lengths.tolist(),
            TransferIntent.FOREGROUND,
        )

    def status(self, handle: MooncakeHandle) -> Result:
        return handle.result

    def send_probe(self, session_id: str) -> int:
        """Lifts the engine's blacklist of a failed session when it answers."""
        return self._engine.send_probe(session_id)

    def close(self) -> None:
        self.deregister(list(self._registrations))
