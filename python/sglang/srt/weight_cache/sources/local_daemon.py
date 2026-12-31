# SPDX-License-Identifier: Apache-2.0
"""Local snapshot discovery and publication, with protocol v2 compatibility."""

from __future__ import annotations

import gc
import logging
import os
import socket
import stat
from typing import Any

import msgspec
import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform

from ..config import check_export_placement, supports_vmm_snapshot, vmm_snapshot_support
from ..legacy_ipc import LegacyIpcReader, start_daemon_liveness_watchdog
from ..protocol import (
    MAX_MSG_SIZE,
    PROTOCOL_VERSION,
    check_ipc_quant_support,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
)
from ..schema import LoadSpec, SnapshotManifest
from ..snapshot_loader import SnapshotLookupResult, SnapshotPublisher, SnapshotSource
from ..transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    VmmFdTransportBackend,
    VmmWeightStorage,
    WeightCacheTransportBackend,
    check_hip_vmm_support,
    check_served_transport,
    create_daemon_transport_backend,
    get_client_transport_backend,
)
from ..vmm_transport import VmmTransport

logger = logging.getLogger(__name__)


class LocalDaemonSource(SnapshotSource):
    """Each rank has a separate daemon. Discover metadata without holding a
    connection across a collective, then reconnect to the agreed publication.
    """

    def __init__(self, load_config: LoadConfig):
        self.load_config = load_config
        self.socket_path = load_config.weight_cache_socket
        self._reply = None

    def discover_publication(
        self, *, model_config, device_config, get_spec, collective
    ):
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
            if collective:
                send_msg(sock, {"type": "query_config", "accept_snapshot": True})
                reply = recv_msg(sock)
                if reply.get("status") != "ok":
                    raise RuntimeError("Daemon discovery failed")
                # The daemon serves one connection at a time. Release it
                # before a potentially slow checkpoint fingerprint or vote.
                sock.close()
                spec = get_spec()
                self._check_config(reply, spec)
                snapshot = reply.get("snapshot", False)
                if type(snapshot) is not bool or snapshot != ("manifest" in reply):
                    raise RuntimeError("Invalid daemon publication format")
            else:
                # Older single-rank daemons support only fetch_state. Snapshots
                # still send metadata alone until the reader passes preflight.
                spec = get_spec()
                reply = self._request_state(
                    sock, spec, accept_snapshot=True, backend=backend
                )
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
                if type(reply.get("pid")) is not int or reply["pid"] <= 0:
                    raise RuntimeError("Missing or invalid snapshot owner PID")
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
                return LegacyIpcReader(self.load_config, transport, lambda: data, key)

        def fetch():
            conn = self._connect_to_daemon(device_config)
            if conn is None:
                raise RuntimeError("Weight cache daemon disappeared after lookup")
            with conn:
                announced = handshake_with_daemon(conn, expected_publication=version)
                if announced != backend:
                    raise RuntimeError("Daemon changed transport after selection")
                state = self._request_state(
                    conn, spec, accept_snapshot=False, backend=announced
                )
                self._check_backend(state, announced, spec)
                if "manifest" in state:
                    raise RuntimeError("Daemon changed snapshot format after selection")
                return transport.recv_fetch_state_response(conn, state)

        return LegacyIpcReader(self.load_config, transport, fetch, key)

    @staticmethod
    def _check_config(reply, spec):
        mismatch = reply.get("status") == "mismatch"
        config = reply.get("daemon_config" if mismatch else "config", {})
        differences = load_spec_mismatches(config, msgspec.to_builtins(spec))
        if mismatch or differences:
            raise RuntimeError(
                f"Daemon config mismatch, field: (daemon, engine): {differences}"
            )

    def _request_state(self, sock, spec, *, accept_snapshot, backend=None):
        fetch_req = {
            "type": "fetch_state",
            "accept_snapshot": accept_snapshot,
            "protocol_version": PROTOCOL_VERSION,
            "config": msgspec.to_builtins(spec),
        }
        if current_platform.is_npu() and backend == VMM_FD_BACKEND:
            from ..npu_vmm import get_npu_bare_tgid

            fetch_req["client_tgid"] = get_npu_bare_tgid()
        send_msg(sock, fetch_req)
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
        )

    def validate_fallback(self, *, spec, device_config):
        if self._reply is not None:
            raise RuntimeError("Cannot fall back after selecting a local daemon")

    def on_loaded(self, *, manifest):
        pid = self._reply["pid"]
        self._reply = None
        start_daemon_liveness_watchdog(pid, fatal=False)
        logger.info("Loaded model via IPC using VMM snapshot %s", manifest.version)

    def _connect_to_daemon(self, device_config):
        """Return None only for an absent socket. All other errors are fatal."""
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

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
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


def create_daemon_publisher(
    *, transport_name: str, device_id: int, spec: LoadSpec, load_format: str
) -> DaemonPublisher:
    if transport_name == VMM_FD_BACKEND and supports_vmm_snapshot(spec, load_format):
        return LocalDaemonPublisher.for_device(device_id)
    return LegacyIpcPublisher(
        create_daemon_transport_backend(transport_name, device_id)
    )


def _release_vmm_model(publisher: DaemonPublisher) -> None:
    # Packing consumes detached aliases. Drop all other owners before copying
    # so each original storage can be reclaimed as its allocation is packed.
    from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

    if hasattr(publisher.model, "release_moe_layer_registry"):
        publisher.model.release_moe_layer_registry()
    publisher.model = None
    _ROPE_DICT.clear()
    gc.collect()


class LocalDaemonPublisher(SnapshotPublisher):
    """Keep a single staged manifest and its serving transport until shutdown."""

    backend_name = VMM_FD_BACKEND

    @classmethod
    def for_device(cls, device_id: int) -> LocalDaemonPublisher:
        return cls(VmmTransport(VmmWeightStorage.for_export(device_id)))

    def __init__(self, transport: VmmTransport):
        self.transport = transport
        self.model: torch.nn.Module | None = None
        self.encoded_manifest: bytes | None = None
        self.spec_digest: str | None = None

    def get_export_transport(self) -> VmmTransport:
        # WeightSnapshotLoader includes preparation failures in the publication vote.
        if self.model is not None:
            current_platform.synchronize()
            _release_vmm_model(self)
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


class LegacyIpcPublisher:
    """Serve the post-processed state dict and non-persistent buffers over IPC."""

    def __init__(self, backend: WeightCacheTransportBackend):
        self._backend = backend
        # Torch IPC clients depend on the original model for their entire lifetime.
        self.model: torch.nn.Module | None = None
        self.state_entries: dict[str, dict[str, Any]] = {}
        self.preloaded_weights_bytes = 0

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def publish(self, *, spec: LoadSpec, gpu_id: int, memory_before_load: int) -> None:
        check_export_placement(spec)
        # Readers can map the weights immediately after publication.
        current_platform.synchronize()
        current_platform.empty_cache()
        self.preloaded_weights_bytes = max(
            0, torch.cuda.memory_reserved(gpu_id) - memory_before_load
        )
        self.export_state(
            preserve_aiter_shuffle=(
                isinstance(self._backend, VmmFdTransportBackend)
                and current_platform.is_rocm()
                and not spec.quant_method
            )
        )
        if self.backend_name == VMM_FD_BACKEND:
            # The caching allocator excludes VMM allocations but may still
            # hold originals that were referenced elsewhere.
            current_platform.empty_cache()
            self.preloaded_weights_bytes = (
                max(0, torch.cuda.memory_reserved(gpu_id) - memory_before_load)
                + self._backend.exported_bytes
            )
        logger.info(
            "[WeightCacheDaemon gpu=%d] Exported %d tensors via %s, "
            "preloaded_weights_bytes=%d",
            gpu_id,
            len(self.state_entries),
            self.backend_name,
            self.preloaded_weights_bytes,
        )

    def export_state(self, *, preserve_aiter_shuffle: bool = False) -> None:
        assert self.model is not None
        # state_dict emits every name of a tied parameter.
        param_flags = {
            name: (
                preserve_aiter_shuffle
                and name.rsplit(".", 1)[-1] in ("w13_weight", "w2_weight")
                and getattr(param, "is_shuffled", False) is True
            )
            for name, param in self.model.named_parameters(remove_duplicate=False)
        }
        # Leave no tensor references outside the mapping consumed by VMM.
        state_tensors = {
            name: (tensor.data, name in param_flags)
            for name, tensor in self.model.state_dict().items()
        }
        state_tensors.update(
            (name, (buf.data, False))
            for name, buf in self.model.named_buffers()
            if name not in state_tensors
        )

        if self.backend_name == VMM_FD_BACKEND:
            _release_vmm_model(self)
        self.state_entries = self._backend.prepare_export(state_tensors)
        if preserve_aiter_shuffle:
            for name, entry in self.state_entries.items():
                if param_flags.get(name):
                    entry["aiter_shuffled"] = True

    def send_state(
        self, conn: socket.socket, *, config: dict, client_tgid: int | None = None
    ) -> None:
        extra = {}
        if current_platform.is_npu():
            from ..npu_vmm import NpuVmmTransportBackend

            if isinstance(self._backend, NpuVmmTransportBackend):
                extra["client_tgid"] = client_tgid
        self._backend.send_fetch_state_response(
            conn,
            config=config,
            entries=self.state_entries,
            pid=os.getpid(),
            preloaded_weights_bytes=self.preloaded_weights_bytes,
            **extra,
        )

    def close(self) -> None:
        self.model = None
        self.state_entries.clear()
        self._backend.close()


DaemonPublisher = LocalDaemonPublisher | LegacyIpcPublisher
