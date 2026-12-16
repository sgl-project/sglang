from __future__ import annotations

from typing import Dict, List, Sequence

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

    write() and write_all() block until batch_transfer_sync returns, then report
    DONE or FAILED; the binding's async batch status call (v0.3.13.post1) also
    blocks. A timeout can leave transfers running after FAILED, for T_err of
    about 5 s (ADR #44186). The protocol's worker threads supply concurrency.
    """

    def __init__(self, *, engine):
        # Shared with HiCache, the encoder and elastic EP: close() never destroys it.
        self._engine = engine
        # Mooncake unregisters by base address, even when different batches
        # of views require different lengths for the same allocation.
        self._bases: Dict[BufferKey, int] = {}
        self._lengths: Dict[int, int] = {}
        # Offsets in Copy are relative to the original view, even when multiple
        # views share a larger physical registration.
        self._view_ptrs: Dict[BufferKey, int] = {}

    @property
    def session_id(self) -> str:
        return self._engine.get_session_id()

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(
        self,
        registrations: Sequence[Registration],
        *,
        register_allocation_spans: bool = False,
    ) -> None:
        """Register in one batch_register call: Ascend's MemFabric merges
        overlapping 2 MiB aligned ranges only within one batch. Growing a
        live span replaces it, so local and peer transfers using that
        allocation must be quiescent, just as for deregister().
        """
        views = [(r.ptr, r.length) for r in registrations if r.length]
        if register_allocation_spans:
            from sglang.srt.disaggregation.mooncake.npu_registration import (
                registration_spans,
            )

            regions = registration_spans(views)
        else:
            regions = {view: view for view in views}
        bases = self._bases.copy()
        lengths = self._lengths.copy()
        for r in registrations:
            if not r.length:
                # A zero-row layer has a wire key but no engine registration.
                bases.pop(r.key, None)
                continue
            base, length = regions[(r.ptr, r.length)]
            bases[r.key] = base
            lengths[base] = max(lengths.get(base, 0), length)

        self._update_registrations(bases, lengths)
        for r in registrations:
            if r.length:
                self._view_ptrs[r.key] = r.ptr
            else:
                self._view_ptrs.pop(r.key, None)

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys."""
        bases = self._bases.copy()
        for key in keys:
            bases.pop(key, None)
        self._update_registrations(bases, self._lengths)
        for key in keys:
            self._view_ptrs.pop(key, None)

    def _update_registrations(
        self, bases: Dict[BufferKey, int], lengths: Dict[int, int]
    ) -> None:
        # Keep the larger span until its last key goes away. A shorter view
        # can reuse it without disturbing the existing registration.
        live = set(bases.values())
        lengths = {base: size for base, size in lengths.items() if base in live}
        remove = [b for b, size in self._lengths.items() if lengths.get(b) != size]
        add = [b for b, size in lengths.items() if self._lengths.get(b) != size]
        if remove and self._engine.batch_deregister(remove) != 0:
            raise RuntimeError("Failed to deregister Mooncake memory")
        if add:
            try:
                self._engine.batch_register(add, [lengths[b] for b in add])
            except Exception:
                if remove:
                    self._engine.batch_register(
                        remove, [self._lengths[b] for b in remove]
                    )
                raise

        self._bases = bases
        self._lengths = lengths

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
        # uint64: XPU pointers can set bit 63.
        src_addrs = [np.uint64(self._view_ptrs[c.src]) + c.ranges[:, 0] for c in copies]
        dst_addrs = [np.uint64(remote.bases[c.dst]) + c.ranges[:, 1] for c in copies]
        lengths = [c.ranges[:, 2] for c in copies]
        ret = self._engine.batch_transfer_sync(
            remote.session_id,
            np.concatenate(src_addrs).tolist(),
            np.concatenate(dst_addrs).tolist(),
            np.concatenate(lengths).tolist(),
            # Decode waits on every PD write, so all of them ride the foreground lane.
            TransferIntent.FOREGROUND,
        )
        if ret == 0:
            return [MooncakeHandle(Result(Status.DONE))]
        # A timeout can return -1 while the batch still accesses memory.
        return [
            MooncakeHandle(
                Result(Status.FAILED, reason=f"batch_transfer_sync returned {ret}")
            )
        ]

    def status(self, handle: MooncakeHandle) -> Result:
        return handle.result

    def send_probe(self, session_id: str) -> int:
        """Lifts the engine's blacklist of a failed session when it answers."""
        return self._engine.send_probe(session_id)

    def close(self) -> None:
        self.deregister(list(self._bases))
