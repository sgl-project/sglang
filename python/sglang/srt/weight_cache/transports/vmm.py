# SPDX-License-Identifier: Apache-2.0
"""Local snapshot transport. Only parameter storages cross the socket as VMM FDs."""

from __future__ import annotations

import socket
from collections.abc import Callable
from typing import Optional

import torch

from sglang.srt.platforms import current_platform

from ..protocol import PROTOCOL_VERSION, handshake_with_daemon, recv_msg, send_msg
from ..schema import SnapshotManifest, StorageMeta
from ..vmm_layout import validate_vmm_layout
from .base import WeightTransport
from .ipc import VMM_FD_BACKEND, VmmWeightStorage


def _shared(meta: StorageMeta) -> bool:
    return meta.device == "cuda" and meta.sharing == "shared_ro"


def _check_layout(source: dict, metadata: dict[str, StorageMeta], uuid: str) -> None:
    """load_diff already describes views. Each VMM entry must be one whole storage."""
    entries = source["entries"]
    sizes = source["allocation_sizes"]
    validate_vmm_layout(entries, sizes)
    if set(entries) != {k for k, m in metadata.items() if _shared(m)}:
        raise ValueError("VMM entries do not match shared storage keys")
    slots = set()
    for key, meta in metadata.items():
        if meta.nbytes <= 0 or meta.device not in ("cpu", "cuda"):
            raise ValueError(f"Invalid VMM storage {key}")
        if meta.device == "cuda" and (not uuid or meta.device_uuid != uuid):
            raise ValueError(f"VMM storage {key} belongs to another GPU")
        if _shared(meta):
            entry = entries[key]
            slot = (entry["alloc_index"], entry["offset"])
            if (
                slot in slots
                or entry["storage_nbytes"] != meta.nbytes
                or entry["dtype"] != "uint8"
                or entry["storage_offset"] != 0
                or entry["shape"] != [meta.nbytes]
                or entry["stride"] != [1]
            ):
                raise ValueError(f"Expected a unique byte slot for storage {key}")
            slots.add(slot)
    if {i for i, _ in slots} != set(range(len(sizes))):
        raise ValueError("Unreferenced VMM allocation")


class VmmTransport(WeightTransport):
    """One immutable daemon publication or a reader of that publication.

    Keep private buffers and host data outside the shared allocations. Their
    usually small byte strings travel on the fetch connection, after preflight,
    and each engine owns its writable copies. No handles live in the manifest.
    """

    def __init__(
        self,
        storage: Optional[VmmWeightStorage] = None,
        *,
        connect: Optional[Callable[[], Optional[socket.socket]]] = None,
    ):
        if (storage is None) == (connect is None):
            raise TypeError("Pass either export storage or a reader connection factory")
        self.storage = storage  # Publisher-owned exports only.
        self._connect = connect
        self._copies: dict[str, torch.Tensor] = {}
        self._mapped_bytes = 0

    def publish(self, *, storages, storages_meta):
        if self.storage is None:
            raise RuntimeError("A VMM reader cannot publish weights")
        if storages.keys() != storages_meta.keys():
            raise ValueError("VMM storage keys do not match metadata")
        shared = {}
        for key, meta in storages_meta.items():
            tensor = storages.pop(key)
            if (
                tensor.device.type != meta.device
                or tensor.dtype != torch.uint8
                or tensor.shape != (meta.nbytes,)
                or not tensor.is_contiguous()
                or tensor.untyped_storage().nbytes() != meta.nbytes
            ):
                raise ValueError(f"Invalid byte storage {key}")
            if _shared(meta):
                shared[key] = (tensor, True)
            else:
                self._copies[key] = tensor.to("cpu", copy=True)
            del tensor
        entries = self.storage.prepare_export(shared)
        source = dict(entries=entries, allocation_sizes=self.storage.allocation_sizes)
        _check_layout(
            source,
            storages_meta,
            current_platform.get_device_uuid(torch.cuda.current_device()),
        )
        return source

    def send(self, conn: socket.socket) -> None:
        if self.storage is None:
            raise RuntimeError("A VMM reader cannot serve weights")
        self.storage.send_fds(conn)
        # Stable wire order independent of dictionary insertion order.
        for key in sorted(self._copies):
            conn.sendall(memoryview(self._copies[key].numpy()))

    @staticmethod
    def check_manifest(manifest: SnapshotManifest, device: torch.device) -> None:
        if device.type != "cuda" or device.index not in (
            None,
            torch.cuda.current_device(),
        ):
            raise ValueError("VMM snapshots require the current GPU")
        _check_layout(
            manifest.source,
            manifest.storages,
            current_platform.get_device_uuid(torch.cuda.current_device()),
        )

    def fetch(
        self,
        *,
        manifest: SnapshotManifest,
        device: torch.device,
        storage: VmmWeightStorage,
    ) -> dict[str, torch.Tensor]:
        self.check_manifest(manifest, device)
        if self._connect is None or (sock := self._connect()) is None:
            raise RuntimeError("VMM daemon disappeared after snapshot selection")
        with sock:
            if (
                handshake_with_daemon(sock, expected_publication=manifest.version)
                != VMM_FD_BACKEND
            ):
                raise RuntimeError("Expected a VMM daemon")
            send_msg(
                sock,
                dict(
                    type="fetch_snapshot",
                    protocol_version=PROTOCOL_VERSION,
                    version=manifest.version,
                    spec_digest=manifest.spec_digest,
                ),
            )
            reply = recv_msg(sock)
            if reply.get("status") != "ok" or reply.get("version") != manifest.version:
                raise RuntimeError("VMM daemon rejected the selected snapshot")
            sizes = manifest.source["allocation_sizes"]
            storage.receive_fds(sock, sizes)
            result = {
                key: storage.import_tensor(entry)
                for key, entry in manifest.source["entries"].items()
            }
            for key, meta in sorted(manifest.storages.items()):
                if _shared(meta):
                    continue
                host = torch.empty(meta.nbytes, dtype=torch.uint8, device="cpu")
                view = memoryview(host.numpy())
                while view:
                    n = sock.recv_into(view)
                    if not n:
                        raise ConnectionError(f"Truncated VMM storage {key}")
                    view = view[n:]
                result[key] = host.to(device) if meta.device == "cuda" else host
        self._mapped_bytes = sum(sizes)
        return result

    @property
    def zero_copy(self):
        return self._mapped_bytes > 0

    @property
    def preloaded_weights_bytes(self):
        return self._mapped_bytes

    def drain(self):
        # The daemon cannot serve until publish_snapshot returns. During
        # shutdown its single-threaded accept loop has already stopped.
        return True

    def close(self):
        self._copies.clear()
        if self.storage is not None:
            self.storage.close()
        self._mapped_bytes = 0
