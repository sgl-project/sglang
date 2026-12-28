# SPDX-License-Identifier: Apache-2.0
"""Local daemon snapshots. Each rank serves one immutable publication."""

from __future__ import annotations

import gc
import logging
import os
import socket
import stat
import threading
import time

import msgspec
import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform

from ..config import vmm_snapshot_support
from ..protocol import (
    MAX_MSG_SIZE,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    recv_msg,
    send_msg,
)
from ..schema import SnapshotManifest
from ..snapshot_loader import SnapshotLookupResult, SnapshotPublisher, SnapshotSource
from ..transport import VMM_FD_BACKEND, VmmWeightStorage
from ..utils import daemon_alive
from ..vmm_transport import VmmTransport

logger = logging.getLogger(__name__)


class LocalDaemonSource(SnapshotSource):
    """Discover one rank's metadata. Reconnect for FDs only after preflight."""

    def __init__(self, load_config: LoadConfig):
        self.socket_path = load_config.weight_cache_socket
        self.required = load_config.weight_cache_mode == "daemon"
        self._reply = None

    def probe(self, *, device_config) -> bytes | None:
        self._reply = None
        sock = self._connect_to_daemon(device_config)
        if sock is None:
            if self.required:
                raise RuntimeError(f"Required daemon missing at {self.socket_path}")
            return None
        # A daemon handles one connection at a time. Never hold it across a vote.
        with sock:
            backend = handshake_with_daemon(sock)
            send_msg(sock, {"type": "query_config", "accept_snapshot": True})
            reply = recv_msg(sock)
        if reply.get("status") != "ok":
            raise RuntimeError("Daemon discovery failed")
        version = reply.get("publication_id")
        if reply.get("snapshot") is False:
            if (
                backend is not None
                or version is not None
                or reply["config"] is not None
            ):
                raise RuntimeError("Inconsistent empty daemon publication")
            return None
        if backend != VMM_FD_BACKEND or reply.get("snapshot") is not True:
            raise RuntimeError("Expected a VMM snapshot from the local daemon")
        if not isinstance(version, str) or not version:
            raise RuntimeError("Expected a versioned daemon publication")
        if type(reply.get("pid")) is not int or reply["pid"] <= 0:
            raise RuntimeError("Missing or invalid snapshot owner PID")
        self._reply = reply
        return version.encode()

    def get_committed_version(self, *, group_tag):
        return self._reply["publication_id"]

    def lookup(self, *, tag, version, device_config):
        manifest = msgspec.msgpack.decode(
            self._reply["manifest"], type=SnapshotManifest
        )
        if manifest.version != version or manifest.spec_digest != tag:
            raise RuntimeError(
                "Daemon snapshot does not match the selected version and rank"
            )
        VmmTransport.check_manifest(manifest, device_config.device)
        return SnapshotLookupResult(
            manifest,
            VmmTransport(connect=lambda: self._connect_to_daemon(device_config)),
            agreement_key=VMM_FD_BACKEND.encode(),
        )

    def validate_manifest(self, *, spec, manifest):
        if reason := vmm_snapshot_support(spec):
            raise RuntimeError(f"Cannot attach to daemon snapshot: {reason}")
        differences = load_spec_mismatches(
            self._reply["config"], msgspec.to_builtins(spec)
        )
        if differences:
            raise RuntimeError(
                f"Daemon config mismatch, field: (daemon, engine): {differences}"
            )

    def validate_fallback(self, *, spec, device_config):
        if self._reply is not None:
            raise RuntimeError("Cannot fall back after selecting a local daemon")

    def on_loaded(self, *, manifest):
        pid = self._reply["pid"]
        self._reply = None
        logger.info("Loaded model via IPC using VMM snapshot %s", manifest.version)

        def watch():
            while daemon_alive(pid):
                time.sleep(5)
            logger.warning(
                "Weight cache daemon (pid=%d) exited. VMM mappings remain valid, serving continues.",
                pid,
            )

        threading.Thread(
            target=watch, name="weight-cache-daemon-watchdog", daemon=True
        ).start()

    def _connect_to_daemon(self, device_config):
        path = self.socket_path
        if path is None:
            path = get_socket_path(
                current_platform.get_device_uuid(device_config.gpu_id)
            )
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return None
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise RuntimeError(f"{path} is not a socket owned by this user")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(30)
            sock.connect(path)
        except FileNotFoundError:
            sock.close()
            return None
        except OSError as exc:
            sock.close()
            raise RuntimeError(f"Failed to connect to daemon at {path}: {exc}") from exc
        return sock


class LocalDaemonPublisher(SnapshotPublisher):
    """Keep a single staged manifest and its serving transport until shutdown."""

    @classmethod
    def for_device(cls, device_id: int) -> LocalDaemonPublisher:
        return cls(VmmTransport(VmmWeightStorage.for_export(device_id)))

    def __init__(self, transport: VmmTransport):
        self.transport = transport
        self.model: torch.nn.Module | None = None
        self.encoded_manifest: bytes | None = None
        self.spec_digest: str | None = None

    def get_export_transport(self) -> VmmTransport:
        # SnapshotLoader includes preparation failures in the publication vote.
        if self.model is not None:
            current_platform.synchronize()
            # The exported aliases keep the storages alive as VMM packs them.
            from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

            self.model = None
            _ROPE_DICT.clear()
            gc.collect()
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

    def send_snapshot(self, conn: socket.socket) -> None:
        self.transport.send(conn)

    def close(self) -> None:
        self.model = None
        self.transport.close()
