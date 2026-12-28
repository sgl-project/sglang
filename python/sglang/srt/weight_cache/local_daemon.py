# SPDX-License-Identifier: Apache-2.0
"""Local daemon discovery for the ordered snapshot loader."""

from __future__ import annotations

import logging
import os
import stat

import msgspec

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform

from .config import vmm_snapshot_support
from .named_tensor import NamedTensorReader, start_daemon_liveness_watchdog
from .protocol import (
    PROTOCOL_VERSION,
    check_ipc_quant_support,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
)
from .schema import SnapshotManifest
from .snapshot_loader import SnapshotLookupResult, SnapshotSource
from .transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    check_hip_vmm_support,
    check_served_transport,
    get_client_transport_backend,
)
from .vmm_transport import VmmTransport

logger = logging.getLogger(__name__)


class LocalDaemonSource(SnapshotSource):
    """Each rank has a separate daemon. Discover metadata without holding a
    connection across a collective, then reconnect to the agreed publication.
    """

    def __init__(self, load_config: LoadConfig):
        self.load_config = load_config
        self.socket_path = load_config.weight_cache_socket
        self._reply = None

    def probe(self, *, model_config, device_config, get_spec, collective):
        self._reply = None
        method, config = resolve_cache_quantization(model_config)
        check_ipc_quant_support(
            method,
            config,
            where="client",
            model_config=model_config,
            device=device_config.device if device_config is not None else None,
        )
        sock = self._connect_to_daemon(device_config)
        if sock is None:
            if self.load_config.weight_cache_mode == "daemon":
                raise RuntimeError(f"Required daemon missing at {self.socket_path}")
            return None

        with sock:
            backend = handshake_with_daemon(sock)
            spec = get_spec()
            if collective:
                send_msg(sock, {"type": "query_config", "accept_snapshot": True})
                reply = recv_msg(sock)
                if reply.get("status") != "ok":
                    raise RuntimeError("Daemon discovery failed")
                self._check_config(reply, spec)
                snapshot = reply.get("snapshot", False)
            else:
                # Older single-rank daemons support only fetch_state. Snapshots
                # still send metadata alone until the reader passes preflight.
                reply = self._request_state(sock, spec, accept_snapshot=True)
                snapshot = "manifest" in reply
                backend = self._check_backend(reply, backend, spec)

            version = reply.get("publication_id")
            if (collective or snapshot) and (
                not isinstance(version, str) or not version
            ):
                raise RuntimeError("Expected a versioned daemon publication")
            check_served_transport(self.load_config.weight_cache_transport, backend)
            check_hip_vmm_support(backend, spec.quant_method)
            key = msgspec.msgpack.encode(
                (version, backend, snapshot, self.load_config.weight_cache_mode)
            )
            if snapshot:
                if backend != VMM_FD_BACKEND:
                    raise RuntimeError("Expected a VMM daemon publication")
                reason = vmm_snapshot_support(spec)
                if reason is not None:
                    raise RuntimeError(f"Cannot attach to daemon snapshot: {reason}")
                self._reply = reply
                return key

            transport = get_client_transport_backend(backend)
            if not collective:
                try:
                    data = transport.recv_fetch_state_response(sock, reply)
                except BaseException:
                    transport.close()
                    raise
                return NamedTensorReader(self.load_config, transport, lambda: data, key)

        def fetch():
            conn = self._connect_to_daemon(device_config)
            if conn is None:
                raise RuntimeError("Weight cache daemon disappeared after lookup")
            with conn:
                announced = handshake_with_daemon(conn, expected_publication=version)
                if announced != backend:
                    raise RuntimeError("Daemon changed transport after selection")
                state = self._request_state(conn, spec, accept_snapshot=False)
                self._check_backend(state, announced, spec)
                if "manifest" in state:
                    raise RuntimeError("Daemon changed snapshot format after selection")
                return transport.recv_fetch_state_response(conn, state)

        return NamedTensorReader(self.load_config, transport, fetch, key)

    @staticmethod
    def _check_config(reply, spec):
        mismatch = reply.get("status") == "mismatch"
        config = reply.get("daemon_config" if mismatch else "config", {})
        differences = load_spec_mismatches(config, msgspec.to_builtins(spec))
        if mismatch or differences:
            raise RuntimeError(
                f"Daemon config mismatch, field: (daemon, engine): {differences}"
            )

    def _request_state(self, sock, spec, *, accept_snapshot):
        send_msg(
            sock,
            {
                "type": "fetch_state",
                "accept_snapshot": accept_snapshot,
                "protocol_version": PROTOCOL_VERSION,
                "config": msgspec.to_builtins(spec),
            },
        )
        reply = recv_msg(sock)
        if reply.get("status") not in ("ok", "mismatch"):
            raise RuntimeError(f"Daemon error: {reply.get('message')}")
        self._check_config(reply, spec)
        return reply

    @staticmethod
    def _check_backend(reply, announced, spec):
        backend = reply.get("transport_backend", TORCH_IPC_BACKEND)
        if announced is not None and announced != backend:
            raise RuntimeError(f"Daemon announced {announced!r} but served {backend!r}")
        if (
            announced is None
            and backend == VMM_FD_BACKEND
            and not spec.quant_method
            and current_platform.is_rocm()
        ):
            raise RuntimeError(
                "HIP vmm_fd requires a daemon that advertises its transport"
            )
        return backend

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

    def validate_fallback(self, *, spec, device_config):
        if self._reply is not None:
            raise RuntimeError("Cannot fall back after selecting a local daemon")

    def on_loaded(self, *, manifest):
        start_daemon_liveness_watchdog(self._reply.get("pid"), fatal=False)
        logger.info("Loaded model via IPC using VMM snapshot %s", manifest.version)

    def _connect_to_daemon(self, device_config):
        """Return None only for an absent socket. All other errors are fatal."""
        import socket as socket_mod

        if self.socket_path is None:
            device_uuid = current_platform.get_device_uuid(int(device_config.gpu_id))
            self.socket_path = get_socket_path(device_uuid)

        # Only connect to a real socket node owned by us: reject a symlink, a
        # plain file, or another user's socket planted at this /tmp path. An
        # absent socket means no daemon -> fall back to disk (return None).
        try:
            st = os.lstat(self.socket_path)
        except FileNotFoundError:
            logger.info(
                f"[weight_cache] Daemon socket not found at {self.socket_path}."
            )
            return None
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise RuntimeError(
                f"[weight_cache] Refusing to connect: "
                f"{self.socket_path} is not a socket owned by this user."
            )

        sock = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
        try:
            sock.settimeout(30)
            sock.connect(self.socket_path)
        except FileNotFoundError:
            # Raced: socket removed between lstat and connect -> treat as absent.
            sock.close()
            return None
        except ConnectionRefusedError:
            sock.close()
            raise RuntimeError(
                f"[weight_cache] Daemon socket exists at "
                f"{self.socket_path} but refused the connection. The daemon may "
                f"have crashed after creating the socket. Check daemon logs."
            )
        except Exception as e:
            sock.close()
            raise RuntimeError(
                f"[weight_cache] Failed to connect to daemon at {self.socket_path}: {e}"
            ) from e

        return sock
