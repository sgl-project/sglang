# SPDX-License-Identifier: Apache-2.0
"""The cache daemon as a snapshot source (roadmap B3, #50943).

The daemon is the owner: it loads its model from the checkpoint, exports and
attests it, and publishes it through its transport, with the snapshot loader's
owner flow and votes among the daemons of the load. An engine on the same GPU
is a reader: its lookup asks that daemon, over the daemon's Unix socket, for
the version published for the engine's LoadSpec, and its transport fetches the
storages on a connection of its own. Votes, preflight, install and validation
are the snapshot loader's.
"""

from __future__ import annotations

import functools
import logging
import os
import signal
import socket
import stat
import threading
import time
from typing import Any, Dict, Optional, Tuple, Union

import msgspec
import torch.nn as nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.platforms import current_platform

from .protocol import (
    MAX_MSG_SIZE,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    post_load_packings,
    recv_msg,
    send_msg,
)
from .schema import LoadSpec, SnapshotManifest
from .snapshot_loader import (
    Exported,
    Found,
    Pending,
    SnapshotLoader,
    WeightsOrigin,
    _group_tag,
    _shares_marker,
)
from .transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    TorchIpcTransport,
    VmmFdTransport,
    WeightTransport,
    check_served_transport,
)

logger = logging.getLogger(__name__)

# How long one exchange with the daemon may take, and how often an engine that
# maps a daemon's memory checks that the daemon still runs.
_CONNECT_TIMEOUT = 30.0
_LIVENESS_POLL_INTERVAL = 5.0
# Pickling's framing of a lookup answer, beside its fields and the manifest.
_LOOKUP_ANSWER_MARGIN = 64 << 10


def _pid_namespace() -> Optional[int]:
    """This process's PID namespace, or None where it cannot be read."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _daemon_alive(pid: int) -> bool:
    """Whether the daemon process ``pid`` is still running.

    A zombie counts as exited. Where nothing reaps exited processes (e.g. a
    container whose PID 1 does not), a killed daemon stays a zombie, and
    signal 0 still succeeds on a zombie.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            proc_stat = f.read()
    except FileNotFoundError:
        # Exited since the signal check, unless there is no procfs at all.
        return not os.path.exists("/proc/self/stat")
    except OSError:
        return True  # unreadable: the signal check decides
    # The command name is in parentheses and may contain spaces and
    # parentheses itself, so the state is the first field after the last ")".
    fields = proc_stat[proc_stat.rfind(b")") + 1 :].split()
    return not fields or fields[0] not in (b"Z", b"X")


_WATCHED_DAEMONS: set[tuple[int, bool]] = set()
_WATCHED_DAEMONS_LOCK = threading.Lock()


def _watch_daemon(pid: int, *, fatal: bool) -> None:
    """Watch the daemon whose memory this engine maps.

    With torch_ipc (``fatal``) the weights, and the addresses CUDA graphs
    captured, dangle once the daemon exits; nothing can repair that in place,
    so this process stops instead of serving from freed memory. vmm_fd
    mappings keep the memory alive: its exit is only logged.
    """
    key = (pid, fatal)
    with _WATCHED_DAEMONS_LOCK:
        if key in _WATCHED_DAEMONS:
            return
        _WATCHED_DAEMONS.add(key)

    def watch() -> None:
        try:
            while _daemon_alive(pid):
                time.sleep(_LIVENESS_POLL_INTERVAL)
            if not fatal:
                logger.warning(
                    "[weight_cache] The daemon (pid=%d) exited. This engine's own VMM "
                    "mappings keep its weights valid; serving continues.",
                    pid,
                )
                return
            logger.critical(
                "[weight_cache] The daemon (pid=%d) exited while this engine maps its "
                "weights through CUDA IPC: they now point to freed memory. Stopping "
                "this process.",
                pid,
            )
            os.kill(os.getpid(), signal.SIGKILL)
        finally:
            with _WATCHED_DAEMONS_LOCK:
                _WATCHED_DAEMONS.discard(key)

    threading.Thread(
        target=watch, name="weight-cache-daemon-watch", daemon=True
    ).start()


def _connect(path: str) -> Optional[socket.socket]:
    """A connection to the daemon at ``path`` after the protocol handshake, or
    None if no daemon is there. Only a socket that this user owns is used."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(
            f"[weight_cache] Refusing to connect: {path} is not a socket owned "
            f"by this user."
        )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(_CONNECT_TIMEOUT)
        sock.connect(path)
        # A daemon of another version refuses here, before it sends anything.
        handshake_with_daemon(sock)
    except FileNotFoundError:  # removed since lstat: no daemon
        sock.close()
        return None
    except ConnectionRefusedError as e:
        sock.close()
        raise RuntimeError(
            f"[weight_cache] The daemon socket {path} refused the connection: "
            f"the daemon may have exited after creating it."
        ) from e
    except BaseException:
        sock.close()
        raise
    return sock


class DaemonRegistry:
    """Daemon side: the manifests this daemon staged, the transport that
    publishes each one's storages, and the version each group tag shows."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: Dict[
            Tuple[str, str], Tuple[SnapshotManifest, WeightTransport]
        ] = {}
        self._visible: Dict[str, str] = {}  # group tag -> version
        self._retracted: set = set()  # (group tag, version), never shown again

    def stage(
        self, tag: str, manifest: SnapshotManifest, transport: WeightTransport
    ) -> None:
        with self._lock:
            self._staged[tag, manifest.version] = (manifest, transport)

    def withdraw(self, tag: str, version: str) -> None:
        with self._lock:
            self._staged.pop((tag, version), None)

    def show(self, group_tag: str, version: str) -> None:
        with self._lock:
            if (group_tag, version) in self._retracted:
                raise RuntimeError(f"version {version} was revoked")
            self._visible[group_tag] = version

    def retract(self, group_tag: str, version: str) -> None:
        with self._lock:
            self._retracted.add((group_tag, version))
            if self._visible.get(group_tag) == version:
                del self._visible[group_tag]

    def find(self, tag: str, group_tag: str) -> Optional[SnapshotManifest]:
        """The manifest of ``tag`` at the version ``group_tag`` shows."""
        with self._lock:
            entry = self._staged.get((tag, self._visible.get(group_tag)))
        return None if entry is None else entry[0]

    def transport(self, tag: str, version: str) -> Optional[WeightTransport]:
        """The transport of a version that some group tag shows."""
        with self._lock:
            if version not in self._visible.values():
                return None
            entry = self._staged.get((tag, version))
        return None if entry is None else entry[1]


class CacheDaemonLoader(SnapshotLoader):
    """The cache daemon as a snapshot source.

    In the daemon (``owner``) it loads from the checkpoint and publishes into
    ``registry``. In an engine it asks the daemon on its GPU, whose socket is
    ``load_config.weight_cache_socket`` or the one named by the GPU's UUID; no
    daemon there means a raw load in client mode, and an error in daemon mode,
    where the engine's own daemon holds the weights.
    """

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        owner: bool = False,
        registry: Optional[DaemonRegistry] = None,
        max_pending_wait: float = 300.0,
    ):
        super().__init__(load_config, owner=owner, max_pending_wait=max_pending_wait)
        if owner and registry is None:
            raise ValueError("A daemon publishes into a registry")
        self._registry = registry
        self._owner_transport: Optional[WeightTransport] = None
        self._spec: Optional[LoadSpec] = None  # what the reader looks up
        self._served: Dict[str, Any] = {}  # the daemon's answer to the lookup
        # Owner: the size of a lookup answer's fields beside the manifest.
        self.answer_fields_bytes = 0
        # GPU memory the daemon's weights take, which this engine maps instead of
        # allocating (ModelRunner.account_preloaded_weights).
        self.preloaded_weights_bytes = 0

    def download_model(self, model_config: ModelConfig) -> None:
        pass  # the daemon downloads; a raw load downloads through its own loader

    def _socket_path(self, device_config: DeviceConfig) -> str:
        if self.load_config.weight_cache_socket:
            return self.load_config.weight_cache_socket
        return get_socket_path(
            current_platform.get_device_uuid(int(device_config.gpu_id))
        )

    def _ask(self, path: str, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sock = _connect(path)
        if sock is None:
            return None
        with sock:
            send_msg(sock, request)
            reply = recv_msg(sock)
        if not isinstance(reply, dict):
            raise RuntimeError(f"[weight_cache] The daemon at {path} sent {reply!r}")
        return reply

    def _open_fetch(self, path: str, tag: str, version: str) -> socket.socket:
        """A connection on which the daemon sends version ``version``'s storages."""
        sock = _connect(path)
        if sock is None:
            raise RuntimeError(f"[weight_cache] The daemon at {path} has exited")
        try:
            send_msg(sock, {"type": "fetch", "tag": tag, "version": version})
            reply = recv_msg(sock)
            if not isinstance(reply, dict) or reply.get("status") != "ok":
                raise RuntimeError(
                    f"[weight_cache] The daemon at {path} did not send version "
                    f"{version}: {reply!r}"
                )
        except BaseException:
            sock.close()
            raise
        return sock

    # -- reader ---------------------------------------------------------------

    def lookup(
        self,
        *,
        spec: LoadSpec,
        device_config: DeviceConfig,
        shared_marker: bool = True,
    ) -> Optional[SnapshotManifest]:
        self._spec, self._served = spec, {}
        return super().lookup(
            spec=spec, device_config=device_config, shared_marker=shared_marker
        )

    def _find(
        self, *, tag: str, group_tag: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        if self._owner:
            return None  # a daemon loads its weights from the checkpoint
        path = self._socket_path(device_config)
        req: Dict[str, Any] = {"type": "lookup", "tag": tag, "group_tag": group_tag}
        role = getattr(self._spec, "role", None)
        if role is not None:
            req["role"] = role
        reply = self._ask(path, req)
        if reply is None:
            if self.load_config.weight_cache_mode == "daemon":
                raise RuntimeError(
                    f"[weight_cache] No weight cache daemon at {path}. In daemon "
                    f"mode this engine's daemon holds the weights on this GPU, so "
                    f"they are never loaded a second time from disk."
                )
            logger.info("[weight_cache] No daemon at %s: loading from disk", path)
            return None
        status = reply.get("status")
        if status == "pending":
            return Pending(retry_after=float(reply.get("retry_after", 1.0)))
        if status == "mismatch":
            theirs = reply.get("config")
            mine = msgspec.to_builtins(self._spec) if self._spec is not None else {}
            raise RuntimeError(
                f"[weight_cache] The daemon at {path} serves other weights; "
                f"(daemon, engine) of every field that differs: "
                f"{load_spec_mismatches(theirs if isinstance(theirs, dict) else {}, mine)}"
            )
        if status != "found":
            raise RuntimeError(
                f"[weight_cache] The daemon at {path} cannot serve this load: "
                f"{reply.get('message', reply)}"
            )
        served = reply.get("transport")
        check_served_transport(self.load_config.weight_cache_transport, served)
        preloaded = reply.get("preloaded_weights_bytes")
        pid = reply.get("pid")
        packings = reply.get("packings")
        if (
            type(preloaded) is not int
            or preloaded < 0
            or type(pid) is not int
            or not isinstance(packings, dict)
            or not isinstance(reply.get("manifest"), bytes)
        ):
            raise RuntimeError(f"[weight_cache] The daemon at {path} sent {reply!r}")
        manifest = msgspec.msgpack.decode(reply["manifest"], type=SnapshotManifest)
        request = functools.partial(self._open_fetch, path, tag, manifest.version)
        if served == TORCH_IPC_BACKEND:
            transport: WeightTransport = TorchIpcTransport(request)
        elif served == VMM_FD_BACKEND:
            transport = VmmFdTransport(request)
        else:
            raise RuntimeError(f"[weight_cache] Unknown transport {served!r}")
        self._served = {
            "version": manifest.version,
            "transport": served,
            "pid": pid,
            "pid_namespace": reply.get("pid_namespace"),
            "packings": packings,
            "preloaded_weights_bytes": preloaded,
        }
        return Found(manifest, transport)

    def _check_raw_fallback(
        self, *, spec: LoadSpec, device_config: DeviceConfig
    ) -> None:
        if self._owner:
            return
        path = self._socket_path(device_config)
        # In daemon mode this engine's own daemon holds the weights, whether or
        # not it answers now.
        if (
            self.load_config.weight_cache_mode != "daemon"
            and self._ask(path, {"type": "ping"}) is None
        ):
            return
        raise RuntimeError(
            f"[weight_cache] The snapshot policy loads this model from disk, and "
            f"the daemon at {path} holds this GPU's weights: a second copy may "
            f"not fit. Stop the daemon, or run this engine with "
            f"--weight-cache-mode off."
        )

    def _preflight(
        self, *, model_config: ModelConfig, manifest: SnapshotManifest
    ) -> None:
        super()._preflight(model_config=model_config, manifest=manifest)
        # The kernels that re-lay weights out at load time must be the daemon's:
        # an installed weight is in the daemon's layout. Read on this engine's
        # own skeleton, before anything of the daemon's is installed into it.
        skeleton, _ = self._prepared_snapshot
        theirs = self._served["packings"]
        mine = post_load_packings(skeleton)
        differ = sorted(
            name
            for name in mine.keys() | theirs.keys()
            if mine.get(name) != theirs.get(name)
        )
        if differ:
            raise RuntimeError(
                f"[weight_cache] This engine's kernels lay out {len(differ)} "
                f"weight(s) other than the daemon's, e.g. {differ[:5]}: start "
                f"both with the same kernel settings."
            )

    def _load_raw(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        import dataclasses

        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.model_loader.loader import get_model_loader

        if (
            not self._owner
            and self.load_config.fallback_load_format == LoadFormat.REMOTE_INSTANCE
        ):
            raw_config = dataclasses.replace(
                self.load_config,
                load_format=LoadFormat.REMOTE_INSTANCE,
                fallback_load_format=LoadFormat.AUTO,
            )
            loader = get_model_loader(raw_config, model_config)
            if hasattr(loader, "_read_the_old_way"):
                return loader._read_the_old_way(
                    model_config=model_config, device_config=device_config
                ).eval()
            return loader.load_model(
                model_config=model_config, device_config=device_config
            ).eval()
        return super()._load_raw(model_config=model_config, device_config=device_config)

    def load_model(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        self.preloaded_weights_bytes = 0
        tic = time.perf_counter()
        model = super().load_model(
            model_config=model_config, device_config=device_config
        )
        if self.origin in (WeightsOrigin.SNAPSHOT, WeightsOrigin.ZERO_COPY):
            if self.origin is WeightsOrigin.ZERO_COPY:
                # Mapped, not allocated here: the daemon's GPU memory.
                self.preloaded_weights_bytes = self._served["preloaded_weights_bytes"]
                namespace = self._served["pid_namespace"]
                if namespace is not None and namespace == _pid_namespace():
                    _watch_daemon(
                        self._served["pid"],
                        fatal=self._served["transport"] == TORCH_IPC_BACKEND,
                    )
                else:
                    # Its pid names another process here, or none.
                    logger.warning(
                        "[weight_cache] The daemon runs in another PID namespace: "
                        "this engine cannot watch it. Keep it running while "
                        "engines map its weights."
                    )
            logger.info(
                "[weight_cache] Installed the daemon's snapshot (version=%s, "
                "origin=%s, transport=%s), total=%.2fs",
                self._served["version"][:12],
                self.origin.value,
                self._served["transport"],
                time.perf_counter() - tic,
            )
        return model

    # -- owner (the daemon) ---------------------------------------------------

    def publish_snapshot(
        self,
        *,
        exported: Exported,
        transport: WeightTransport,
        group,
    ) -> SnapshotManifest:
        spec = self._prepared_spec
        self._owner_transport = transport
        manifest = super().publish_snapshot(
            exported=exported, transport=transport, group=group
        )
        # The leader announced; every daemon shows the version to its engines
        # only now that every rank of the load published it.
        assert spec is not None
        self._registry.show(
            _group_tag(spec, shared=_shares_marker(group)), manifest.version
        )
        return manifest

    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        # A lookup answer carries the manifest and the daemon's fields: one an
        # engine could not read fails the vote after staging on every rank,
        # before anything is visible.
        size = len(msgspec.msgpack.encode(manifest)) + self.answer_fields_bytes
        if size > MAX_MSG_SIZE - _LOOKUP_ANSWER_MARGIN:
            raise RuntimeError(
                f"a lookup answer would take over {size} bytes, more than the "
                f"{MAX_MSG_SIZE}-byte message cap"
            )
        self._registry.stage(tag, manifest, self._owner_transport)

    def _announce(self, *, tag: str, version: str) -> None:
        self._registry.show(tag, version)

    def _retract(self, *, tag: str, version: str) -> None:
        self._registry.retract(tag, version)

    def _withdraw(self, *, tag: str, manifest: SnapshotManifest) -> None:
        self._registry.withdraw(tag, manifest.version)
