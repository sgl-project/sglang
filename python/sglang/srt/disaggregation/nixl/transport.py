from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import torch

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
_PENDING = Result(Status.PENDING)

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


class NixlHandle(Handle):
    def __init__(
        self,
        *,
        xfer: Any = None,
        result: Optional[Result] = None,
        error: Optional[BaseException] = None,
    ):
        self.xfer = xfer
        # Set once final; a handle that never posted starts final.
        self.result = result
        # What NIXL raised creating, posting or polling this transfer, if anything.
        self.error = error


class _Layout(msgspec.Struct, frozen=True):
    """A NIXL dlist prepared from `runs`; write_prepared() selects its blocks by
    flat index, runs in order."""

    runs: Tuple[StridedRun, ...]
    allow_expansion: bool
    dlist: Any


class NixlTransport(Transport):
    def __init__(self, *, agent: Any):
        # One agent per KVManager, owned here: close() also drops its peers.
        self._agent = agent
        # (ptr, length, device) each key is registered with. Keys sharing a
        # region share one engine registration.
        self._registrations: Dict[BufferKey, _Region] = {}
        self._remotes: Dict[str, NixlRemoteBuffers] = {}
        # Prepared dlists by side ("" for this side, else the peer's agent name)
        # and layout name; reload() rebuilds a peer's from their kept runs.
        self._layouts: Dict[str, Dict[str, _Layout]] = {}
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
    def agent_metadata(self) -> bytes:
        return self._agent.get_agent_metadata()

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
        registered_regions = set(self._registrations.values())
        # Keys of each region NIXL has not registered yet, recorded only once it
        # has, so a retry after a failed call registers them again.
        pending: Dict[_Region, List[BufferKey]] = {}
        for r in registrations:
            if r.length == 0:
                # An elided entry keeps its position; nothing writes it.
                continue
            region = (r.ptr, r.length, r.device)
            if region in registered_regions:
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

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys.

        A key keeps its address while a local prepared layout uses it: that
        dlist holds the address it had when prepared."""
        in_use = {
            run.key
            for layout in self._layouts.get("", {}).values()
            for run in layout.runs
        }.intersection(keys)
        if in_use:
            raise ValueError(
                f"Buffers {sorted(map(str, in_use))} back a prepared layout"
            )
        released_regions = {
            self._registrations.pop(key) for key in keys if key in self._registrations
        }
        unused_regions = released_regions - set(self._registrations.values())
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

    def import_registration(
        self,
        *,
        agent_name: str,
        metadata: bytes,
        bases: Dict[BufferKey, int],
        devices: Dict[BufferKey, int],
    ) -> NixlRemoteBuffers:
        """Import the current registration fields and load the peer's agent."""
        self._agent.add_remote_agent(metadata)
        remote = NixlRemoteBuffers(
            agent_name=agent_name, metadata=metadata, bases=bases, devices=devices
        )
        self._remotes[agent_name] = remote
        return remote

    def is_loaded(self, remote: NixlRemoteBuffers) -> bool:
        """False once NIXL dropped the peer, as it does after a remote disconnect."""
        return self._agent.check_remote_metadata(remote.agent_name)

    def reload(self, remote: NixlRemoteBuffers) -> None:
        """Load a dropped peer again and rebuild the dlists prepared over it. A
        failed load or rebuild leaves the peer dropped, its dlists kept for a later
        reload.

        No write_prepared() over this peer may run concurrently."""
        # Unreachable until rebuilt: a dlist prepared before the reload is invalid
        # once the peer is loaded again.
        stale = self._layouts.pop(remote.agent_name, {})
        try:
            self._agent.add_remote_agent(remote.metadata)
        except Exception:
            self._layouts[remote.agent_name] = stale
            raise
        try:
            rebuilt = {
                name: msgspec.structs.replace(
                    layout,
                    dlist=self._prepare_dlist(
                        remote=remote,
                        runs=layout.runs,
                        allow_expansion=layout.allow_expansion,
                    ),
                )
                for name, layout in stale.items()
            }
        except Exception:
            self.unload(remote)
            # The peer is dropped again, so a stale dlist can only fail to post.
            self._layouts[remote.agent_name] = stale
            raise
        self._layouts[remote.agent_name] = rebuilt

    def discard_registration(self, remote: NixlRemoteBuffers) -> None:
        """Roll back a new peer whose transfer preparation failed."""
        self._layouts.pop(remote.agent_name, None)
        self._remotes.pop(remote.agent_name, None)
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
        """One NIXL transfer per (source, destination) memory kind: a NIXL
        descriptor list holds a single memory kind."""
        groups: Dict[Tuple[str, str], List[Copy]] = {}
        for c in copies:
            kinds = (
                _mem_kind(self._registrations[c.src][2]),
                _mem_kind(remote.devices[c.dst]),
            )
            groups.setdefault(kinds, []).append(c)
        return [
            self._post_copies(remote=remote, kinds=kinds, copies=group)
            for kinds, group in groups.items()
        ]

    def _post_copies(
        self, *, remote: NixlRemoteBuffers, kinds: Tuple[str, str], copies: List[Copy]
    ) -> NixlHandle:
        if (
            copies
            and len(copies[0].ranges) > 0
            and all(c.ranges is copies[0].ranges for c in copies)
        ):
            r = np.asarray(copies[0].ranges, dtype=np.uint64)
            m, n0 = len(copies), len(r)
            s_locs = [self._locate(None, c.src) for c in copies]
            d_locs = [self._locate(remote, c.dst) for c in copies]
            s_bases = np.array([b for b, _ in s_locs], dtype=np.uint64)
            s_devs = np.array([_nixl_device_id(d) for _, d in s_locs], dtype=np.uint64)
            d_bases = np.array([b for b, _ in d_locs], dtype=np.uint64)
            d_devs = np.array([_nixl_device_id(d) for _, d in d_locs], dtype=np.uint64)

            src_3d = np.empty((m, n0, 3), dtype=np.uint64)
            dst_3d = np.empty((m, n0, 3), dtype=np.uint64)
            np.add(s_bases[:, None], r[None, :, 0], out=src_3d[:, :, 0])
            src_3d[:, :, 1] = r[None, :, 2]
            src_3d[:, :, 2] = s_devs[:, None]

            np.add(d_bases[:, None], r[None, :, 1], out=dst_3d[:, :, 0])
            dst_3d[:, :, 1] = r[None, :, 2]
            dst_3d[:, :, 2] = d_devs[:, None]
            src_reqs = src_3d.reshape(m * n0, 3)
            dst_reqs = dst_3d.reshape(m * n0, 3)
        else:
            total = sum(len(c.ranges) for c in copies)
            src_reqs = np.empty((total, 3), dtype=np.uint64)
            dst_reqs = np.empty((total, 3), dtype=np.uint64)
            pos = 0
            for c in copies:
                s_base, s_dev = self._locate(None, c.src)
                d_base, d_dev = self._locate(remote, c.dst)
                n = len(c.ranges)
                if not n:
                    continue
                end = pos + n
                r = np.asarray(c.ranges, dtype=np.uint64)
                np.add(np.uint64(s_base), r[:, 0], out=src_reqs[pos:end, 0])
                src_reqs[pos:end, 1] = r[:, 2]
                src_reqs[pos:end, 2] = _nixl_device_id(s_dev)

                np.add(np.uint64(d_base), r[:, 1], out=dst_reqs[pos:end, 0])
                dst_reqs[pos:end, 1] = r[:, 2]
                dst_reqs[pos:end, 2] = _nixl_device_id(d_dev)
                pos = end
        try:
            xfer = self._agent.initialize_xfer(
                "WRITE",
                self._agent.get_xfer_descs(src_reqs, kinds[0]),
                self._agent.get_xfer_descs(dst_reqs, kinds[1]),
                remote.agent_name,
            )
        except Exception as e:
            reason = f"NIXL could not create the transfer: {e}"
            return NixlHandle(result=Result(Status.FAILED, reason=reason), error=e)
        if not xfer:
            reason = "NIXL could not create the transfer"
            return NixlHandle(result=Result(Status.FAILED, reason=reason))
        return self._post(xfer)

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
    ) -> None:
        """Prepare and keep the NIXL dlist `layout` from runs over local buffers
        (remote None) or a peer's, replacing one of that name.

        Tries the strided API first and falls back to expanding one descriptor
        per block when the installed NIXL rejects the Nx5 layout; with
        allow_expansion False that raises TypeError instead.
        """
        dlist = self._prepare_dlist(
            remote=remote, runs=runs, allow_expansion=allow_expansion
        )
        side = "" if remote is None else remote.agent_name
        self._layouts.setdefault(side, {})[layout] = _Layout(
            runs=tuple(runs), allow_expansion=allow_expansion, dlist=dlist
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
        side = "" if remote is None else remote.agent_name
        return layout in self._layouts.get(side, {})

    def discard_prepared(
        self, *, remote: Optional[NixlRemoteBuffers], layout: str
    ) -> None:
        side = "" if remote is None else remote.agent_name
        self._layouts.get(side, {}).pop(layout, None)

    def write_prepared(
        self,
        *,
        src_layout: str,
        src_indices: np.ndarray,
        remote: NixlRemoteBuffers,
        dst_layout: str,
        dst_indices: np.ndarray,
    ) -> List[NixlHandle]:
        """Write the blocks of local `src_layout` at `src_indices` into those of
        the peer's `dst_layout` at `dst_indices`."""
        src = self._layouts[""][src_layout].dlist
        dst = self._layouts[remote.agent_name][dst_layout].dlist
        try:
            xfer = self._agent.make_prepped_xfer(
                "WRITE", src, src_indices, dst, dst_indices
            )
        except Exception as e:
            reason = f"NIXL could not create the transfer: {e}"
            return [NixlHandle(result=Result(Status.FAILED, reason=reason), error=e)]
        if not xfer:
            reason = "NIXL could not create the transfer"
            return [NixlHandle(result=Result(Status.FAILED, reason=reason))]
        return [self._post(xfer)]

    def _post(self, xfer: Any) -> NixlHandle:
        # The NIXL Python API raises on a failed post rather than returning "ERR".
        try:
            state = self._agent.transfer(xfer)
        except Exception as e:
            reason, error = f"NIXL rejected the post: {e}", e
        else:
            if state != "ERR":
                return NixlHandle(xfer=xfer)
            reason, error = "NIXL rejected the post", None
        return NixlHandle(
            xfer=xfer, result=Result(Status.FAILED, reason=reason), error=error
        )

    def status(self, handle: NixlHandle) -> Result:
        if handle.result is not None:
            return handle.result
        try:
            state = self._agent.check_xfer_state(handle.xfer)
        except Exception as e:
            # Not proof that the write into the peer's memory is over.
            result = Result(Status.FAILED, reason=f"NIXL state unreadable: {e}")
            handle.error = e
        else:
            if state == "DONE":
                result = _DONE
            elif state == "ERR":
                result = Result(Status.FAILED, reason="NIXL reported ERR")
            else:
                return _PENDING
        handle.result = result
        return result

    def close(self) -> None:
        self._layouts.clear()
        for remote in list(self._remotes.values()):
            if self.is_loaded(remote):
                self.unload(remote)
        self._remotes.clear()
        self.deregister(list(self._registrations))
