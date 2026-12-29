# SPDX-License-Identifier: Apache-2.0
"""Copy a rank's snapshot storages with one-sided NIXL UCX reads."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable

import msgspec
import torch

from .schema import SnapshotManifest
from .transport import WeightTransport

# Even a rejected post can leave DMA in flight. Retain the handle, agent and
# registered destinations until the failed worker exits.
_FAILED_READS: list[NixlTransport] = []
_READ_TIMEOUT_S = 300


class _Region(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    address: int
    nbytes: int
    device: int  # CUDA ordinal on the seed, or -1 for CPU.

    def descriptor(self) -> tuple[int, int, int]:
        # NIXL uses device 0 for DRAM.
        return self.address, self.nbytes, max(self.device, 0)


class _Export(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    agent_name: str
    metadata: bytes
    regions: dict[str, _Region]


def _create_agent():
    from nixl._api import nixl_agent, nixl_agent_config

    agent = nixl_agent(str(uuid.uuid4()), nixl_agent_config(backends=[]))
    agent.create_backend("UCX", {})
    return agent


def _by_kind(regions: dict[str, _Region]) -> dict[str, list[str]]:
    groups = {}
    for name, region in regions.items():
        kind = "DRAM" if region.device == -1 else "VRAM"
        groups.setdefault(kind, []).append(name)
    return groups


class NixlTransport(WeightTransport):
    """One seed export or one reader's temporary UCX session."""

    def __init__(self, *, check_version: Callable[[], None] | None = None):
        self._check_version = check_version
        self._agent = None
        self._remote = None
        self._registrations = []
        self._tensors = ()
        self._xfer = None

    def _register(self, tensors: dict[str, torch.Tensor]) -> dict[str, _Region]:
        self._tensors = tuple(tensors.values())
        regions = {
            name: _Region(t.data_ptr(), t.nbytes, t.get_device())
            for name, t in tensors.items()
        }
        # UCX accesses memory outside the stream ordering of the CUDA allocator.
        for device in {t.device for t in self._tensors if t.is_cuda}:
            torch.cuda.current_stream(device).synchronize()
        for kind, names in _by_kind(regions).items():
            descs = self._agent.register_memory(
                [(*regions[name].descriptor(), "") for name in names], kind
            )
            if not descs:
                raise RuntimeError(f"NIXL snapshot {kind} registration failed")
            self._registrations.append(descs)
        return regions

    def publish(self, *, storages, storages_meta):
        if self._check_version is not None or self._agent is not None:
            raise RuntimeError("Expected a fresh NIXL snapshot exporter")
        if not storages or storages.keys() != storages_meta.keys():
            raise ValueError("Invalid NIXL snapshot export")
        tensors = {}
        for name, meta in storages_meta.items():
            tensor = storages[name]
            if (
                meta.device not in ("cpu", "cuda")
                or tensor.device.type != meta.device
                or tensor.dtype != torch.uint8
                or tensor.shape != (meta.nbytes,)
                or not tensor.is_contiguous()
                or meta.nbytes <= 0
                or meta.sharing not in ("private", "shared_ro")
            ):
                raise ValueError(f"Invalid NIXL byte storage {name}")
            # Seed warmup may mutate private buffers while readers attach.
            tensors[name] = tensor.clone() if meta.sharing == "private" else tensor
        self._agent = _create_agent()
        regions = self._register(tensors)
        metadata = self._agent.get_agent_metadata()
        if not metadata:
            raise RuntimeError("Missing NIXL snapshot agent metadata")
        return msgspec.to_builtins(
            _Export(self._agent.name, metadata, regions), builtin_types=(bytes,)
        )

    @staticmethod
    def check_manifest(manifest: SnapshotManifest, device: torch.device) -> _Export:
        export = msgspec.convert(manifest.source, type=_Export, builtin_types=(bytes,))
        if (
            not export.agent_name
            or not export.metadata
            or not export.regions
            or export.regions.keys() != manifest.storages.keys()
            or device.type not in ("cuda", "cpu")
        ):
            raise ValueError("NIXL export does not match snapshot storages")
        for name, meta in manifest.storages.items():
            region = export.regions[name]
            if (
                meta.device not in ("cpu", device.type)
                or meta.sharing not in ("private", "shared_ro")
                or not -1 <= region.device < 1 << 31
                or (region.device == -1) != (meta.device == "cpu")
                or region.nbytes != meta.nbytes
                or not 0 < region.nbytes < 1 << 63
                or region.address <= 0
                or region.address + region.nbytes > 1 << 64
            ):
                raise ValueError(f"Invalid NIXL region for storage {name}")
        return export

    def fetch(self, *, manifest, device, storage):
        export = self.check_manifest(manifest, device)
        if self._check_version is None or self._agent is not None:
            raise RuntimeError("Expected a fresh NIXL snapshot reader")
        self._check_version()
        self._agent = _create_agent()
        self._remote = self._agent.add_remote_agent(export.metadata)
        # NIXL 1.5.2 returns bytes despite the Python API's str annotation.
        if isinstance(self._remote, bytes):
            self._remote = self._remote.decode()
        if self._remote != export.agent_name:
            raise ValueError("NIXL agent name does not match snapshot metadata")
        result = {
            name: torch.empty(
                meta.nbytes,
                dtype=torch.uint8,
                device="cpu" if meta.device == "cpu" else device,
            )
            for name, meta in manifest.storages.items()
        }
        local = self._register(result)
        for kind, names in _by_kind(local).items():
            self._read(
                kind=kind,
                local=[local[name].descriptor() for name in names],
                remote=[export.regions[name].descriptor() for name in names],
            )
        return result

    def _read(self, *, kind, local, remote):
        self._xfer = self._agent.initialize_xfer(
            "READ",
            self._agent.get_xfer_descs(local, kind),
            self._agent.get_xfer_descs(remote, kind),
            self._remote,
        )
        if not self._xfer:
            raise RuntimeError(f"NIXL snapshot {kind} read creation failed")
        try:
            deadline = time.monotonic() + _READ_TIMEOUT_S
            state = self._agent.transfer(self._xfer)
            while state == "PROC":
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"NIXL snapshot {kind} read timed out")
                time.sleep(0)
                state = self._agent.check_xfer_state(self._xfer)
            if state != "DONE":
                raise RuntimeError(f"NIXL snapshot {kind} read failed ({state})")
        except BaseException:
            _FAILED_READS.append(self)
            raise
        self._agent.release_xfer_handle(self._xfer)
        self._xfer = None

    def drain(self):
        # Startup rollback precedes exposure of any shard through the seed.
        return True

    @property
    def zero_copy(self):
        return False

    def close(self):
        if self in _FAILED_READS:
            return
        if self._remote is not None:
            self._agent.remove_remote_agent(self._remote)
            self._remote = None
        while self._registrations:
            self._agent.deregister_memory(self._registrations[-1])
            self._registrations.pop()
        self._agent = None
        self._tensors = ()
