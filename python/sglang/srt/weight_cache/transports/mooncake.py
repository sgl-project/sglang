# SPDX-License-Identifier: Apache-2.0
"""Copy a rank's complete snapshot storages with the R-Fork transfer engine."""

from __future__ import annotations

from collections.abc import Callable

import msgspec
import torch

from ..schema import SnapshotManifest
from ..transport import WeightTransport

# A failed synchronous read can still have outstanding DMA. Keep the engine
# and registered destinations alive until the failed worker exits.
_FAILED_READS: list[MooncakeTransport] = []


class _Regions(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    session_id: str
    addresses: dict[str, int]


class MooncakeTransport(WeightTransport):
    """One seed export or one reader's temporary memory registrations."""

    def __init__(
        self,
        engine,
        *,
        session_id: str = "",
        check_version: Callable[[], None] | None = None,
    ):
        self._engine = engine
        self._session_id = session_id
        self._check_version = check_version
        self._registered: dict[int, torch.Tensor] = {}

    def _register(self, tensor: torch.Tensor) -> int:
        ptr = tensor.data_ptr()
        status = self._engine.register_memory(ptr, tensor.nbytes)
        if status != 0:
            raise RuntimeError(f"Mooncake snapshot registration failed ({status})")
        self._registered[ptr] = tensor
        return ptr

    def publish(self, *, storages, storages_meta):
        if not self._session_id or storages.keys() != storages_meta.keys():
            raise ValueError("Invalid Mooncake snapshot export")
        addresses = {}
        for name, meta in storages_meta.items():
            tensor = storages[name]
            if (
                tensor.device.type != meta.device
                or tensor.dtype != torch.uint8
                or tensor.shape != (meta.nbytes,)
                or not tensor.is_contiguous()
                or meta.nbytes <= 0
            ):
                raise ValueError(f"Invalid Mooncake byte storage {name}")
            # Warmup can modify buffers while the seed is serving readers.
            if meta.sharing == "private":
                tensor = tensor.clone()
            addresses[name] = self._register(tensor)
        if any(t.is_cuda for t in self._registered.values()):
            torch.cuda.current_stream().synchronize()
        return dict(session_id=self._session_id, addresses=addresses)

    @staticmethod
    def check_manifest(manifest: SnapshotManifest, device: torch.device) -> _Regions:
        regions = msgspec.convert(manifest.source, type=_Regions)
        if (
            not regions.session_id
            or regions.addresses.keys() != manifest.storages.keys()
        ):
            raise ValueError("Mooncake regions do not match snapshot storages")
        for name, meta in manifest.storages.items():
            ptr = regions.addresses[name]
            if (
                meta.device not in ("cpu", device.type)
                or meta.nbytes <= 0
                or ptr <= 0
                or ptr + meta.nbytes > 1 << 64
            ):
                raise ValueError(f"Invalid Mooncake region for storage {name}")
        return regions

    def fetch(self, *, manifest, device, storage):
        regions = self.check_manifest(manifest, device)
        if self._check_version is None:
            raise RuntimeError("A Mooncake export cannot fetch weights")
        self._check_version()
        result = {
            name: torch.empty(
                meta.nbytes,
                dtype=torch.uint8,
                device="cpu" if meta.device == "cpu" else device,
            )
            for name, meta in manifest.storages.items()
        }
        # RDMA writes are outside the stream ordering of the caching allocator.
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        local = [self._register(tensor) for tensor in result.values()]
        try:
            status = self._engine.batch_transfer_sync_read(
                regions.session_id,
                local,
                [regions.addresses[name] for name in result],
                [tensor.nbytes for tensor in result.values()],
            )
            if status != 0:
                raise RuntimeError(f"Mooncake snapshot read failed ({status})")
        except BaseException:
            _FAILED_READS.append(self)
            raise
        return result

    def drain(self):
        # Rollback happens before the startup pipe exposes any shard.
        return True

    @property
    def zero_copy(self):
        return False

    def close(self):
        if self in _FAILED_READS:
            return
        for ptr in list(self._registered):
            status = self._engine.unregister_memory(ptr)
            if status != 0:
                raise RuntimeError(
                    f"Mooncake snapshot deregistration failed ({status})"
                )
            del self._registered[ptr]
