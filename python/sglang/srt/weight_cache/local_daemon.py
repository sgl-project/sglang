# SPDX-License-Identifier: Apache-2.0
"""Rank-local discovery and publication for the weight cache daemon."""

from __future__ import annotations

import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import msgspec

from .config import vmm_snapshot_support
from .protocol import MAX_MSG_SIZE, handshake_with_daemon, recv_msg, send_msg
from .schema import LoadSpec, SnapshotManifest
from .snapshot_loader import (
    SnapshotLookupResult,
    SnapshotPublisher,
    SnapshotSelection,
    SnapshotSource,
)
from .transport import VMM_FD_BACKEND, VmmWeightStorage
from .vmm_transport import VmmTransport


@dataclass(frozen=True)
class LocalDaemonSource(SnapshotSource):
    """An immutable local publication. Discovery acquires metadata only.

    Each daemon serves one socket at a time. Close it before agreement or
    construction, then reopen the exact publication during transport.fetch().
    Imported handles keep the allocation alive after the daemon exits.
    """

    selection: SnapshotSelection
    pid: Optional[int]
    _encoded: bytes
    _connect: Callable[[], Optional[socket.socket]]

    @staticmethod
    def query(sock: socket.socket) -> tuple[Optional[str], dict]:
        """Ask for a marker and optional manifest, never for handles."""
        backend = handshake_with_daemon(sock)
        send_msg(sock, {"type": "query_config", "accept_snapshot": True})
        reply = recv_msg(sock)
        version = reply.get("publication_id")
        if reply.get("status") != "ok" or not isinstance(version, str) or not version:
            raise RuntimeError(
                "Multi-rank loading requires a daemon with a publication ID"
            )
        return backend, reply

    @classmethod
    def from_reply(
        cls, *, spec: LoadSpec, backend, reply, connect
    ) -> LocalDaemonSource:
        # Single-rank clients piggyback discovery on the first fetch_state.
        # A multi-rank client receives the same metadata from query_config.
        version = reply.get("publication_id")
        if backend != VMM_FD_BACKEND or not isinstance(version, str) or not version:
            raise RuntimeError("Expected a versioned VMM daemon publication")
        reason = vmm_snapshot_support(spec)
        if reason is not None:
            raise RuntimeError(f"Cannot attach to daemon snapshot: {reason}")
        return cls(
            SnapshotSelection(spec, version),
            reply.get("pid"),
            reply["manifest"],
            connect,
        )

    def get_committed_version(self, *, group_tag):
        return self.selection.version

    def lookup(self, *, tag, version, device_config):
        manifest = msgspec.msgpack.decode(self._encoded, type=SnapshotManifest)
        if (
            version != self.selection.version
            or manifest.version != version
            or manifest.spec_digest != tag
        ):
            raise RuntimeError(
                "Daemon snapshot does not match the selected version and rank"
            )
        VmmTransport.check_manifest(manifest, device_config.device)
        return SnapshotLookupResult(manifest, VmmTransport(connect=self._connect))

    def validate_fallback(self, *, spec, device_config):
        raise RuntimeError("Cannot fall back to disk after selecting a local daemon")


class LocalDaemonPublisher(SnapshotPublisher):
    """Keep a single staged manifest and its serving transport until shutdown."""

    backend_name = VMM_FD_BACKEND

    @classmethod
    def for_device(cls, device_id: int) -> LocalDaemonPublisher:
        return cls(VmmTransport(VmmWeightStorage.for_export(device_id)))

    def __init__(self, transport: VmmTransport):
        self.transport = transport
        self.encoded_manifest: Optional[bytes] = None
        self.spec_digest: Optional[str] = None

    def get_export_transport(self):
        return self.transport

    def stage(self, *, tag, manifest):
        encoded = msgspec.msgpack.encode(manifest)
        # Leave room for the config and message framing.
        if len(encoded) > MAX_MSG_SIZE - (1 << 20):
            raise ValueError("Snapshot manifest exceeds the daemon message limit")
        self.encoded_manifest = encoded
        self.spec_digest = manifest.spec_digest

    def commit(self, *, group_tag, version):
        # The launcher exposes the socket only after all ranks have staged
        # their manifests and released NCCL.
        pass

    def discard(self, *, tag, group_tag, version):
        self.encoded_manifest = None
        self.spec_digest = None
