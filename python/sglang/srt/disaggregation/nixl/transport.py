from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.nixl.buffers import NixlBufferDesc
from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.runtime_context import get_device
from sglang.srt.utils.aiter import pin_aiter_hip_runtime
from sglang.srt.utils.common import run_with_deadline

logger = logging.getLogger(__name__)


class Registration(msgspec.Struct, frozen=True):
    key: BufferKey
    ptr: int
    length: int
    # GPU index, or -1 for page-locked host memory.
    device: int


class StridedRun(msgspec.Struct, frozen=True):
    """`count` blocks of `length` bytes in buffer `key`; block i starts at
    offset + i * stride."""

    key: BufferKey
    offset: int
    length: int
    stride: int
    count: int


_DONE = Result(Status.DONE)

# (ptr, length, device): one engine registration.
_Region = Tuple[int, int, int]


def _mem_kind(device: int) -> str:
    return "DRAM" if device < 0 else "VRAM"


def _nixl_device_id(device: int) -> int:
    # NIXL names page-locked host memory as device 0.
    return max(device, 0)


def _expand_runs(runs: np.ndarray) -> np.ndarray:
    """Expand Nx5 runs into one (addr, len, dev_id) descriptor per block."""
    parts = []
    for addr, length, dev_id, stride, count in runs.tolist():
        out = np.empty((count, 3), dtype=np.uint64)
        out[:, 0] = addr + np.arange(count, dtype=np.uint64) * stride
        out[:, 1] = length
        out[:, 2] = dev_id
        parts.append(out)
    return np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.uint64)


class NixlRemoteBuffers(RemoteBuffers):
    def __init__(
        self,
        *,
        agent_name: str,
        metadata: bytes,
        bases: Dict[BufferKey, int],
        devices: Dict[BufferKey, int],
    ):
        self.agent_name = agent_name
        # Kept so that reload() can restore a peer NIXL dropped.
        self.metadata = metadata
        self.bases = bases
        self.devices = devices


class NixlTransferError(RuntimeError):
    """A post or poll failed, so a NIC may still be touching the buffers."""

    def __init__(self, reason: str, *, rejected: bool = False):
        super().__init__(reason)
        self.rejected = rejected


class NixlFailure(Result, frozen=True, kw_only=True):
    # Keep creation errors distinct from writes whose completion is unknown.
    error: Exception


class NixlHandle(Handle):
    def __init__(self, result: Result):
        self.result = result


class _Layout(msgspec.Struct, frozen=True):
    """A NIXL dlist prepared from `runs`; write_prepared() selects its blocks by
    flat index, runs in order."""

    runs: Tuple[StridedRun, ...]
    allow_expansion: bool
    dlist: Any
    optional: bool = False


class NixlTransport(Transport):
    """Synchronous writes over a NIXL agent shared by the transfer workers."""

    def __init__(self, *, agent: Any):
        # One agent per KVManager, owned here: close() also drops its peers.
        self._agent = agent
        # (ptr, length, device) each key is registered with. Keys sharing a
        # region share one engine registration.
        self._registrations: Dict[BufferKey, _Region] = {}
        self._remotes: Dict[str, List[NixlRemoteBuffers]] = {}
        # Prepared dlists by side (None for this side, else the imported remote)
        # and layout name; reload() rebuilds a peer's from their kept runs.
        self._layouts: Dict[Optional[NixlRemoteBuffers], Dict[str, _Layout]] = {}
        # Newer NIXL prepares compressed (addr, len, dev_id, stride, count) runs
        # directly; cleared on the first TypeError to expand per block instead.
        self._use_strided_descs = True

    @classmethod
    def create(
        cls,
        *,
        backend: str,
        backend_params: Dict[str, str],
        num_threads: int,
        gpu_id: int,
        init_timeout_s: float,
    ) -> NixlTransport:
        try:
            from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t
        except ImportError as e:
            raise ImportError(
                "Please install NIXL by following the instructions at "
                "https://github.com/ai-dynamo/nixl/blob/main/README.md "
                "to run SGLang with NixlTransferEngine."
            ) from e

        # NixlKVManager.transfer_worker and _start_bootstrap_thread run concurrently
        # so we cannot use sync_mode=None which is thread-unsafe.
        agent_config = nixl_agent_config(
            backends=[],
            num_threads=num_threads,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT,
        )
        pin_aiter_hip_runtime()
        agent = nixl_agent(str(uuid.uuid4()), agent_config)
        backend_params = dict(backend_params)
        if num_threads > 0:
            # TODO: Remove this once NIXL passes thread parameters from
            # nixl_agent_config to explicitly-created backends.
            if backend == "UCX" or backend == "OBJ":
                backend_params.setdefault("num_threads", str(num_threads))
            elif backend == "GDS_MT":
                backend_params.setdefault("thread_count", str(num_threads))
            elif backend == "UCCL":
                backend_params.setdefault("num_cpus", str(num_threads))

        def create_backend():
            torch.get_device_module(get_device().device).set_device(gpu_id)
            return agent.create_backend(backend, backend_params)

        run_with_deadline(
            create_backend,
            timeout_s=init_timeout_s,
            what=f"NIXL create_backend({backend!r}, {backend_params})",
        )

        available_plugins = agent.get_plugin_list()
        if backend not in available_plugins:
            raise ValueError(
                f"NIXL backend '{backend}' not found. Available: {available_plugins}. "
                f"Please install the required NIXL plugin or choose from: {available_plugins}"
            )
        return cls(agent=agent)

    @property
    def agent_name(self) -> str:
        return self._agent.name

    @property
    def supports_strided_runs(self) -> bool:
        return self._use_strided_descs

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(self, registrations: Sequence[Registration]) -> None:
        """Register in one register_memory call per memory kind: a NIXL
        registration list holds a single memory kind."""
        self.deregister(
            [
                r.key
                for r in registrations
                if self._registrations.get(r.key, (r.ptr, r.length, r.device))
                != (r.ptr, r.length, r.device)
            ]
        )
        registered_regions = {r for r in self._registrations.values() if r[1]}
        # Keys of each region NIXL has not registered yet, recorded only once it
        # has, so a retry after a failed call registers them again.
        pending: Dict[_Region, List[BufferKey]] = {}
        zero_len: List[Tuple[BufferKey, _Region]] = []
        for r in registrations:
            region = (r.ptr, r.length, r.device)
            if r.length == 0:
                # Elided or unregistered entries keep their position for export.
                zero_len.append((r.key, region))
            elif region in registered_regions:
                self._registrations[r.key] = region
            else:
                pending.setdefault(region, []).append(r.key)
        for kind, regions in self._by_mem_kind(pending).items():
            descs = self._agent.register_memory(self._reg_descs(regions), kind)
            if not descs:
                raise RuntimeError(
                    f"NIXL memory registration failed for {len(regions)} {kind} regions"
                )
            for region in regions:
                for key in pending[region]:
                    self._registrations[key] = region
        for key, region in zero_len:
            self._registrations[key] = region

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys.

        A key keeps its address while a local prepared layout uses it: that
        dlist holds the address it had when prepared."""
        # Fresh scratch keys need no scan of concurrently changing layouts.
        if not keys:
            return
        in_use = {
            run.key
            for layout in self._layouts.get(None, {}).values()
            for run in layout.runs
        }.intersection(keys)
        if in_use:
            raise ValueError(
                f"Buffers {sorted(map(str, in_use))} back a prepared layout"
            )
        released_regions = {
            self._registrations.pop(key) for key in keys if key in self._registrations
        }
        unused_regions = {
            region
            for region in released_regions - set(self._registrations.values())
            if region[1]
        }
        for kind, regions in self._by_mem_kind(unused_regions).items():
            self._agent.deregister_memory(
                self._agent.get_reg_descs(self._reg_descs(regions), kind)
            )

    @staticmethod
    def _reg_descs(regions: List[_Region]) -> List[Tuple[int, int, int, str]]:
        return [(ptr, length, _nixl_device_id(dev), "") for ptr, length, dev in regions]

    @staticmethod
    def _by_mem_kind(regions: Iterable[_Region]) -> Dict[str, List[_Region]]:
        grouped: Dict[str, List[_Region]] = {}
        for region in regions:
            grouped.setdefault(_mem_kind(region[2]), []).append(region)
        return grouped

    def export_buffers(self, keys: Sequence[BufferKey]) -> NixlBufferDesc:
        regions = [self._registrations[key] for key in keys]
        return NixlBufferDesc(
            agent_name=self.agent_name,
            metadata=self._agent.get_agent_metadata(),
            bases=[ptr for ptr, _, _ in regions],
            devices=[device for _, _, device in regions],
        )

    def import_buffers(
        self, desc: NixlBufferDesc, keys: Sequence[BufferKey]
    ) -> NixlRemoteBuffers:
        bases = dict(zip(keys, desc.bases, strict=True))
        devices = dict(zip(keys, desc.devices, strict=True))
        existing = self._remotes.get(desc.agent_name)
        if existing:
            if existing[-1].metadata != desc.metadata:
                raise ValueError(
                    f"NIXL agent {desc.agent_name!r} was imported again with "
                    "different metadata"
                )
        else:
            self._agent.add_remote_agent(desc.metadata)
        remote = NixlRemoteBuffers(
            agent_name=desc.agent_name,
            metadata=desc.metadata,
            bases=bases,
            devices=devices,
        )
        self._remotes.setdefault(desc.agent_name, []).append(remote)
        return remote

    def matches_remote(
        self,
        remote: NixlRemoteBuffers,
        desc: NixlBufferDesc,
        keys: Sequence[BufferKey],
    ) -> bool:
        return (
            remote.agent_name == desc.agent_name
            and remote.metadata == desc.metadata
            and len(keys) == len(desc.bases) == len(desc.devices)
            and remote.bases == dict(zip(keys, desc.bases))
            and remote.devices == dict(zip(keys, desc.devices))
        )

    def is_loaded(self, remote: NixlRemoteBuffers) -> bool:
        """False once NIXL dropped the peer, as it does after a remote disconnect."""
        return self._agent.check_remote_metadata(remote.agent_name)

    def reload(self, remote: NixlRemoteBuffers) -> None:
        """Load a dropped peer again and rebuild the dlists prepared over every
        import of that agent. A failed load or rebuild leaves the peer dropped,
        its dlists kept for a later reload.

        No write_prepared() over this peer may run concurrently."""
        # Unreachable until rebuilt: reloading an agent invalidates every dlist
        # prepared over any import of that agent_name.
        targets = list(self._remotes.get(remote.agent_name, (remote,)))
        if remote not in targets:
            targets.append(remote)
        stale = {r: self._layouts.pop(r, {}) for r in targets}
        try:
            self._agent.add_remote_agent(remote.metadata)
        except Exception:
            for r, layouts in stale.items():
                if layouts:
                    self._layouts[r] = layouts
            raise
        try:
            rebuilt: Dict[NixlRemoteBuffers, Dict[str, _Layout]] = {}
            for r, layouts in stale.items():
                required = {
                    name: msgspec.structs.replace(
                        layout,
                        dlist=self._prepare_dlist(
                            remote=r,
                            runs=layout.runs,
                            allow_expansion=layout.allow_expansion,
                        ),
                    )
                    for name, layout in layouts.items()
                    if not layout.optional
                }
                if required:
                    rebuilt[r] = required
        except Exception:
            self.unload(remote)
            # The peer is dropped again, so a stale dlist can only fail to post.
            for r, layouts in stale.items():
                if layouts:
                    self._layouts[r] = layouts
            raise
        for r, layouts in stale.items():
            for name, layout in layouts.items():
                if not layout.optional:
                    continue
                try:
                    rebuilt.setdefault(r, {})[name] = msgspec.structs.replace(
                        layout,
                        dlist=self._prepare_dlist(
                            remote=r,
                            runs=layout.runs,
                            allow_expansion=layout.allow_expansion,
                        ),
                    )
                except Exception as e:
                    logger.warning(
                        "NIXL reload dropped optional layout %s for %s: %s",
                        name,
                        r.agent_name,
                        e,
                    )
        self._layouts.update(rebuilt)

    def discard_registration(self, remote: NixlRemoteBuffers) -> None:
        """Roll back a new peer whose transfer preparation failed."""
        self._layouts.pop(remote, None)
        remotes = self._remotes.get(remote.agent_name)
        if remotes is None or remote not in remotes:
            return
        remotes.remove(remote)
        if not remotes:
            del self._remotes[remote.agent_name]
            self.unload(remote)

    def unload(self, remote: NixlRemoteBuffers) -> None:
        self._agent.remove_remote_agent(remote.agent_name)

    def write(
        self,
        remote: NixlRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> NixlHandle:
        return self.write_all(remote, [Copy(src=src, dst=dst, ranges=ranges)])[0]

    def write_all(
        self, remote: NixlRemoteBuffers, copies: Sequence[Copy]
    ) -> List[NixlHandle]:
        """NIXL requires one descriptor list per memory kind. Finish each
        group before submitting the next and report one final result."""
        if not copies:
            return []
        groups: Dict[Tuple[str, str], List[Copy]] = {}
        for c in copies:
            kinds = (
                _mem_kind(self._registrations[c.src][2]),
                _mem_kind(remote.devices[c.dst]),
            )
            groups.setdefault(kinds, []).append(c)
        try:
            for kinds, group in groups.items():
                self._write_copies(remote, kinds, group)
        except Exception as exc:
            return [NixlHandle(NixlFailure(Status.FAILED, reason=str(exc), error=exc))]
        return [NixlHandle(_DONE)]

    def _write_copies(
        self, remote: NixlRemoteBuffers, kinds: Tuple[str, str], copies: List[Copy]
    ) -> None:
        src_reqs = np.vstack(
            [self._descs(*self._locate(None, c.src), c.ranges[:, 0], c) for c in copies]
        )
        dst_reqs = np.vstack(
            [
                self._descs(*self._locate(remote, c.dst), c.ranges[:, 1], c)
                for c in copies
            ]
        )
        xfer = self._agent.initialize_xfer(
            "WRITE",
            self._agent.get_xfer_descs(src_reqs, kinds[0]),
            self._agent.get_xfer_descs(dst_reqs, kinds[1]),
            remote.agent_name,
        )
        self._transfer_sync(xfer)

    def _locate(
        self, remote: Optional[NixlRemoteBuffers], key: BufferKey
    ) -> Tuple[int, int]:
        """(base address, device) of `key` on this side (remote None) or a peer."""
        if remote is None:
            ptr, _, device = self._registrations[key]
            return ptr, device
        return remote.bases[key], remote.devices[key]

    @staticmethod
    def _descs(base: int, device: int, offsets: np.ndarray, copy: Copy) -> np.ndarray:
        # uint64: Intel XPU addresses have bit 63 set and overflow int64.
        out = np.empty((len(offsets), 3), dtype=np.uint64)
        out[:, 0] = np.uint64(base) + offsets.astype(np.uint64, copy=False)
        out[:, 1] = copy.ranges[:, 2]
        out[:, 2] = _nixl_device_id(device)
        return out

    def prepare(
        self,
        remote: Optional[NixlRemoteBuffers],
        layout: str,
        runs: Sequence[StridedRun],
        *,
        allow_expansion: bool = True,
        optional: bool = False,
    ) -> None:
        """Prepare and keep the NIXL dlist `layout` from runs over local buffers
        (remote None) or a peer's, replacing one of that name.

        Tries the strided API first and falls back to expanding one descriptor
        per block when the installed NIXL rejects the Nx5 layout; with
        allow_expansion False that raises TypeError instead. An optional layout
        is dropped rather than unloading the peer if reload() cannot rebuild it.
        """
        dlist = self._prepare_dlist(
            remote=remote, runs=runs, allow_expansion=allow_expansion
        )
        self._layouts.setdefault(remote, {})[layout] = _Layout(
            runs=tuple(runs),
            allow_expansion=allow_expansion,
            dlist=dlist,
            optional=optional,
        )

    def _prepare_dlist(
        self,
        *,
        remote: Optional[NixlRemoteBuffers],
        runs: Sequence[StridedRun],
        allow_expansion: bool,
    ) -> Any:
        peer_name = "" if remote is None else remote.agent_name
        located = [self._locate(remote, r.key) for r in runs]
        # The protocol prepares one memory kind per list (see _kv_xfer_mem_segments).
        kind = _mem_kind(located[0][1])
        # uint64: Intel XPU addresses have bit 63 set and overflow int64.
        array = np.array(
            [
                (base + r.offset, r.length, _nixl_device_id(device), r.stride, r.count)
                for r, (base, device) in zip(runs, located)
            ],
            dtype=np.uint64,
        ).reshape(-1, 5)
        if self._use_strided_descs:
            try:
                return self._agent.prep_xfer_dlist(peer_name, array, kind)
            except TypeError:
                logger.warning_once(
                    "Installed NIXL does not support strided descriptors, "
                    "falling back to per-block descriptors."
                )
                self._use_strided_descs = False
        if not allow_expansion:
            raise TypeError("Installed NIXL does not support strided descriptors")
        descs = self._agent.get_xfer_descs(_expand_runs(array), kind)
        return self._agent.prep_xfer_dlist(peer_name, descs, kind)

    def is_prepared(self, *, remote: Optional[NixlRemoteBuffers], layout: str) -> bool:
        """False while reload() rebuilds the peer's dlists."""
        return layout in self._layouts.get(remote, {})

    def discard_prepared(
        self, *, remote: Optional[NixlRemoteBuffers], layout: str
    ) -> None:
        self._layouts.get(remote, {}).pop(layout, None)

    def write_prepared(
        self,
        *,
        src_layout: str,
        src_indices: np.ndarray,
        remote: NixlRemoteBuffers,
        dst_layout: str,
        dst_indices: np.ndarray,
    ) -> None:
        """Write the blocks of local `src_layout` at `src_indices` into those of
        the peer's `dst_layout` at `dst_indices`."""
        src = self._layouts[None][src_layout].dlist
        dst = self._layouts[remote][dst_layout].dlist
        xfer = self._agent.make_prepped_xfer(
            "WRITE", src, src_indices, dst, dst_indices
        )
        self._transfer_sync(xfer)

    def _transfer_sync(self, xfer: Any) -> None:
        if not xfer:
            raise RuntimeError("NIXL could not create the transfer")
        # A rejected post can already have writes on the wire. Creation
        # failures above are safe to report without suppressing the abort ACK.
        try:
            state = self._agent.transfer(xfer)
        except Exception as exc:
            raise NixlTransferError(
                f"NIXL rejected the post: {exc}", rejected=True
            ) from exc
        if state == "ERR":
            raise NixlTransferError("NIXL rejected the post", rejected=True)
        while state != "DONE":
            try:
                state = self._agent.check_xfer_state(xfer)
            except Exception as exc:
                raise NixlTransferError(f"NIXL state unreadable: {exc}") from exc
            if state == "ERR":
                raise NixlTransferError("NIXL reported ERR")
            if state != "DONE":
                time.sleep(0)

    def status(self, handle: NixlHandle) -> Result:
        return handle.result

    def close(self) -> None:
        if self._agent is None:
            return
        try:
            # Prepared descriptors borrow both local and imported memory.
            dlists = {
                id(layout.dlist): layout.dlist
                for layouts in self._layouts.values()
                for layout in layouts.values()
                if layout.dlist is not None
            }
            self._layouts.clear()
            for dlist in dlists.values():
                try:
                    self._agent.release_dlist_handle(dlist)
                except Exception:
                    logger.exception("Failed to release NIXL dlist %s", id(dlist))

            peers = list(self._remotes.values())
            self._remotes.clear()
            for remotes in peers:
                remote = remotes[-1]
                try:
                    if self.is_loaded(remote):
                        self.unload(remote)
                except Exception:
                    logger.exception("Failed to unload NIXL peer %s", remote.agent_name)
            self.deregister(list(self._registrations))
        finally:
            self._agent = None
