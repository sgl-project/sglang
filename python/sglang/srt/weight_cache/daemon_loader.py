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

import dataclasses
import functools
import logging
import os
import signal
import socket
import stat
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    publishes each one's storages, pinned VMM layouts, and the version each
    group tag shows."""

    def __init__(self, *, on_stage=None, on_withdraw=None) -> None:
        self._lock = threading.Lock()
        self._staged: Dict[
            Tuple[str, str], Tuple[SnapshotManifest, WeightTransport]
        ] = {}
        self._visible: Dict[str, str] = {}  # group tag -> version
        self._last_committed: Dict[str, str] = {}  # group tag -> last logical committed version (survives evict)
        self._committed: set = set()  # versions published via show() and not retracted
        self._retracted: set = set()  # (group tag, version), never shown again
        self._pinned_layouts: Dict[str, Any] = {}  # tag -> PinnedVmmLayout
        self._tag_group: Dict[str, str] = {}  # tag -> group_tag
        # Phase 3 Tier 0 aliases: content_digest -> primary strict digest
        self._tier0_tag_alias: Dict[str, str] = {}
        self._tier0_group_alias: Dict[str, str] = {}
        self._on_stage = on_stage
        self._on_withdraw = on_withdraw

    def register_tier0_alias(
        self,
        *,
        tier0_tag: str,
        tier0_group_tag: str,
        primary_tag: str,
        primary_group_tag: str,
    ) -> None:
        """Register a Phase 3 Tier 0 content-sharding alias so pure-replica DP
        clients (e.g. DP=4 hitting a DP=1 daemon) resolve zero-copy."""
        with self._lock:
            self._tier0_tag_alias[tier0_tag] = primary_tag
            self._tier0_group_alias[tier0_group_tag] = primary_group_tag

    def has_version(self, tag: str, version: str) -> bool:
        with self._lock:
            ever = getattr(self, "_ever_staged", None)
            if ever is not None and (tag, version) in ever:
                return True
            return (tag, version) in self._staged or version in self._committed

    def stage(
        self, tag: str, manifest: SnapshotManifest, transport: WeightTransport
    ) -> None:
        with self._lock:
            ever = getattr(self, "_ever_staged", None)
            if ever is None:
                ever = set()
                self._ever_staged = ever
            uncommitted = getattr(self, "_uncommitted", None)
            if uncommitted is None:
                uncommitted = set()
                self._uncommitted = uncommitted
            if (tag, manifest.version) in self._staged or (
                tag,
                manifest.version,
            ) in ever:
                raise RuntimeError(
                    f"[DaemonRegistry] refusing to overwrite or reuse version "
                    f"{manifest.version[:12]} for tag {tag[:12]}"
                )
        if self._on_stage is not None:
            self._on_stage(tag, manifest, transport)
        with self._lock:
            if (tag, manifest.version) in self._staged or (
                tag,
                manifest.version,
            ) in self._ever_staged:
                raise RuntimeError(
                    f"[DaemonRegistry] concurrent stage collision for version "
                    f"{manifest.version[:12]} on tag {tag[:12]}"
                )
            self._staged[tag, manifest.version] = (manifest, transport)
            self._ever_staged.add((tag, manifest.version))
            self._uncommitted.add((tag, manifest.version))
            pinned = getattr(transport, "pinned_layout", None)
            if pinned is not None and tag not in self._pinned_layouts:
                self._pinned_layouts[tag] = pinned

    def withdraw(self, tag: str, version: str) -> None:
        with self._lock:
            entry = self._staged.pop((tag, version), None)
            uncommitted = getattr(self, "_uncommitted", None)
            if uncommitted is not None:
                uncommitted.discard((tag, version))
        if entry is not None and self._on_withdraw is not None:
            self._on_withdraw(tag, version, entry[1])

    def show(self, group_tag: str, version: str) -> None:
        with self._lock:
            if (group_tag, version) in self._retracted:
                raise RuntimeError(f"version {version} was revoked")
            self._visible[group_tag] = version
            self._last_committed[group_tag] = version
            self._committed.add(version)
            uncommitted = getattr(self, "_uncommitted", None)
            for tag, ver in self._staged:
                if ver == version:
                    self._tag_group[tag] = group_tag
                    if uncommitted is not None:
                        uncommitted.discard((tag, ver))

    def retract(self, group_tag: str, version: str) -> None:
        with self._lock:
            self._retracted.add((group_tag, version))
            self._committed.discard(version)
            if self._visible.get(group_tag) == version:
                del self._visible[group_tag]
            if self._last_committed.get(group_tag) == version:
                del self._last_committed[group_tag]

    def last_committed_version(self, group_tag: str) -> Optional[str]:
        """Last logical committed version for ``group_tag`` (survives ``evict``
        so Mode A Sleep+evict followed by ``reload(parent_version=v0)`` succeeds)."""
        with self._lock:
            return self._last_committed.get(group_tag)

    def find(
        self,
        tag: str,
        group_tag: str,
        *,
        version: Optional[str] = None,
    ) -> Optional[SnapshotManifest]:
        """The manifest of ``tag`` at ``version`` (if committed) or at the
        version ``group_tag`` currently shows. Also resolves Phase 3 Tier 0
        content-sharding aliases if no exact strict match exists."""
        with self._lock:
            resolved_tag = self._tier0_tag_alias.get(tag, tag)
            resolved_group = self._tier0_group_alias.get(group_tag, group_tag)
            if version is not None:
                if (
                    version not in self._committed
                    or (resolved_group, version) in self._retracted
                ):
                    return None
                wanted = version
            else:
                wanted = self._visible.get(resolved_group)
            if wanted is None:
                return None
            entry = self._staged.get((resolved_tag, wanted))
        return None if entry is None else entry[0]

    def transport(self, tag: str, version: str) -> Optional[WeightTransport]:
        """The transport of a committed version."""
        with self._lock:
            resolved_tag = self._tier0_tag_alias.get(tag, tag)
            if version not in self._visible.values() and version not in self._committed:
                return None
            entry = self._staged.get((resolved_tag, version))
        return None if entry is None else entry[1]

    def transport_for_version(
        self, tag: str, version: str
    ) -> Optional[WeightTransport]:
        """Direct staged transport lookup by ``(tag, version)``."""
        with self._lock:
            entry = self._staged.get((tag, version))
        return None if entry is None else entry[1]

    def pinned_layout(self, tag: str) -> Optional[Any]:
        with self._lock:
            return self._pinned_layouts.get(tag)

    def set_pinned_layout(self, tag: str, layout: Any) -> None:
        with self._lock:
            self._pinned_layouts[tag] = layout

    def visible_versions(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._visible)

    def pinned_versions(self, tag: Optional[str] = None) -> List[Tuple[str, str]]:
        with self._lock:
            if tag is None:
                return list(self._staged.keys())
            return [(t, v) for (t, v) in self._staged if t == tag]

    def evict(
        self,
        *,
        tag: Optional[str] = None,
        version: Optional[str] = None,
        keep_visible: bool = False,
        exclude_keys: Optional[set] = None,
    ) -> List[Tuple[str, str, WeightTransport]]:
        """Remove staged versions matching ``(tag, version)`` (wildcards if None).

        When ``keep_visible=True``, never removes the currently visible version
        nor any uncommitted version currently between ``stage()`` and ``show()``.
        ``exclude_keys`` additionally protects versions with active reader leases.
        """
        evicted: List[Tuple[str, str, WeightTransport]] = []
        protected = exclude_keys or set()
        with self._lock:
            visible_vals = set(self._visible.values())
            uncommitted = getattr(self, "_uncommitted", None) or set()
            for key in list(self._staged.keys()):
                t, v = key
                if tag is not None and t != tag:
                    continue
                if version is not None and v != version:
                    continue
                if key in protected or key in uncommitted:
                    continue
                if keep_visible and v in visible_vals:
                    continue
                _, transport = self._staged.pop(key)
                evicted.append((t, v, transport))
                for gt in [g for g, gv in self._visible.items() if gv == v]:
                    # Only clear visible pointer if no other tag shares it or tag matched
                    if tag is None or self._tag_group.get(t) == gt:
                        del self._visible[gt]
                if not any(sv == v for _, sv in self._staged):
                    self._committed.discard(v)
        return evicted


@dataclasses.dataclass
class PreparedRunnerHotswap:
    """Per-runner staged hot-swap state produced before Vote 1."""

    manifest: SnapshotManifest
    diff: Any  # HotswapDiff
    vmm_swap: Any  # PreparedVmmSwap
    version_changed: bool
    need_graph_recapture: bool
    expert_map_tensor: Optional[Any] = None  # Optional[torch.Tensor] from check_expert_map
    is_eplb_only_swap: bool = False
    dcp_refresh_plan: Optional[Any] = None  # Pre-materialized contiguous Q/K/V plan before Vote 2


@dataclasses.dataclass(frozen=True)
class Tier1CompositeSource:
    """One same-node weight cache daemon snapshot discovered for Tier 1
    cross-parallelism assembly (e.g. PP=1->PP=2, EP=2->EP=4, P<->D switch)."""

    socket_path: str
    tag: str
    version: str
    transport_name: str
    device_uuid: str
    composite_manifest: Any
    snapshot_manifest: SnapshotManifest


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

    def _open_fetch(
        self,
        path: str,
        tag: str,
        version: str,
        *,
        alloc_indices: Optional[Sequence[int]] = None,
        request_lease: bool = True,
    ) -> socket.socket:
        """A connection on which the daemon sends version ``version``'s storages."""
        sock = _connect(path)
        if sock is None:
            raise RuntimeError(f"[weight_cache] The daemon at {path} has exited")
        try:
            if alloc_indices is not None:
                req: Dict[str, Any] = {
                    "type": "fetch_delta",
                    "tag": tag,
                    "version": version,
                    "alloc_indices": [int(i) for i in alloc_indices],
                    "lease": bool(request_lease),
                }
            else:
                req = {
                    "type": "fetch",
                    "tag": tag,
                    "version": version,
                    "lease": bool(request_lease),
                }
            send_msg(sock, req)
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

    def _discover_tier1_sources(
        self, *, spec: Any, device_config: DeviceConfig
    ) -> List[Tier1CompositeSource]:
        """Discover all same-node daemon snapshots matching ``spec.checkpoint_id``
        and ``spec.role`` for Tier 1 cross-parallelism assembly."""
        if (
            self._owner
            or not isinstance(spec, LoadSpec)
            or bool(spec.quant_method)
            or spec.role != "target"
        ):
            return []
        from .cross_parallel import CompositeManifest, _spec_packing_sig
        from .protocol import discover_daemon_socket_paths
        from .snapshot_loader import SNAPSHOT_POLICY_DIGEST

        want_packing_sig = _spec_packing_sig(spec)
        candidate_socks: List[str] = list(discover_daemon_socket_paths())
        try:
            local_sock = self._socket_path(device_config)
            if local_sock not in candidate_socks and os.path.exists(local_sock):
                candidate_socks.append(local_sock)
        except Exception:
            pass

        sources: List[Tier1CompositeSource] = []
        for sock_path in sorted(set(candidate_socks)):
            try:
                reply = self._ask(
                    sock_path,
                    {
                        "type": "lookup_composite",
                        "checkpoint_id": spec.checkpoint_id,
                        "role": spec.role,
                    },
                )
            except Exception:
                continue
            if not isinstance(reply, dict) or reply.get("status") != "found":
                continue
            served = reply.get("transport")
            try:
                check_served_transport(self.load_config.weight_cache_transport, served)
            except Exception:
                continue
            comp_raw = reply.get("composite_manifest")
            snap_raw = reply.get("manifest")
            tag_k = reply.get("tag")
            ver_k = reply.get("version")
            if (
                not isinstance(comp_raw, bytes)
                or not isinstance(snap_raw, bytes)
                or not isinstance(tag_k, str)
                or not isinstance(ver_k, str)
            ):
                continue
            try:
                snap_m = msgspec.msgpack.decode(snap_raw, type=SnapshotManifest)
                if snap_m.policy_digest != SNAPSHOT_POLICY_DIGEST:
                    continue
                comp_m = msgspec.msgpack.decode(comp_raw, type=CompositeManifest)
                # Filter out incompatible dtype/packing or stale checkpoint files
                # BEFORE pre_load_check voting so extra incompatible daemons on
                # one node never skew PP ballots or bypass daemon-mode mismatch!
                if (
                    comp_m.packing_sig != want_packing_sig
                    or comp_m.weight_files != spec.weight_files
                ):
                    continue
                comp_m = msgspec.structs.replace(comp_m, source_id=sock_path)
            except Exception:
                continue
            sources.append(
                Tier1CompositeSource(
                    socket_path=sock_path,
                    tag=tag_k,
                    version=ver_k,
                    transport_name=str(served),
                    device_uuid=str(reply.get("device_uuid", "")),
                    composite_manifest=comp_m,
                    snapshot_manifest=snap_m,
                )
            )
        return sources

    def open_tier1_transport(self, source: Tier1CompositeSource) -> WeightTransport:
        """Open a reader transport to a discovered Tier 1 source daemon."""
        request = functools.partial(
            self._open_fetch, source.socket_path, source.tag, source.version
        )
        if source.transport_name == TORCH_IPC_BACKEND:
            return TorchIpcTransport(request)
        if source.transport_name == VMM_FD_BACKEND:
            return VmmFdTransport(request)
        raise RuntimeError(
            f"[weight_cache] Unknown Tier 1 transport {source.transport_name!r}"
        )

    def _find(
        self, *, tag: str, group_tag: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        if self._owner:
            return None  # a daemon loads its weights from the checkpoint
        self._tier1_sources = None
        path = self._socket_path(device_config)
        req: Dict[str, Any] = {"type": "lookup", "tag": tag, "group_tag": group_tag}
        role = getattr(self._spec, "role", None)
        if role is not None:
            req["role"] = role
        if isinstance(self._spec, LoadSpec):
            from .cross_parallel import is_tier0_pure_replica_dp_eligible

            if is_tier0_pure_replica_dp_eligible(self._spec):
                req["tier0_tag"] = self._spec.content_digest(include_rank=True)
                req["tier0_group_tag"] = self._spec.content_digest(include_rank=False)
        reply = self._ask(path, req)
        if reply is None:
            if self.load_config.weight_cache_mode == "daemon":
                raise RuntimeError(
                    f"[weight_cache] No weight cache daemon at {path}. In daemon "
                    f"mode this engine's daemon holds the weights on this GPU, so "
                    f"they are never loaded a second time from disk."
                )
            # In client mode, check whether peer same-node daemons hold reusable
            # Tier 1 components for this checkpoint (e.g. PP=1 daemon on GPU0
            # serving PP=2 on GPU1, or EP=2 daemons serving EP=4).
            tier1 = self._discover_tier1_sources(
                spec=self._spec, device_config=device_config
            )
            if tier1:
                self._tier1_sources = tier1
                return None
            logger.info("[weight_cache] No daemon at %s: loading from disk", path)
            return None
        status = reply.get("status")
        if status == "pending":
            return Pending(retry_after=float(reply.get("retry_after", 1.0)))
        if status == "mismatch":
            # Topology differs from local daemon's LoadSpec (e.g. PP=1->PP=2,
            # EP=2->EP=4, P<->D Role Switch): try online Tier 1 cross-parallelism!
            tier1 = self._discover_tier1_sources(
                spec=self._spec, device_config=device_config
            )
            if tier1:
                self._tier1_sources = tier1
                return None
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
        fetch_tag = tag
        if isinstance(reply.get("tier0_matched_tag"), str):
            fetch_tag = reply["tier0_matched_tag"]
            manifest = msgspec.structs.replace(
                manifest,
                source={
                    **manifest.source,
                    "tier0_content_digest": reply.get("tier0_content_digest"),
                },
            )
        request = functools.partial(self._open_fetch, path, fetch_tag, manifest.version)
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
            if "version" in self._served:
                logger.info(
                    "[weight_cache] Installed the daemon's snapshot (version=%s, "
                    "origin=%s, transport=%s), total=%.2fs",
                    self._served["version"][:12],
                    self.origin.value,
                    self._served["transport"],
                    time.perf_counter() - tic,
                )
            else:
                logger.info(
                    "[weight_cache] Installed Tier 1 cross-parallel snapshot "
                    "(origin=%s), total=%.2fs",
                    self.origin.value,
                    time.perf_counter() - tic,
                )
        return model

    # -- reader runtime RL hot-swap & Sleep/Wake ------------------------------

    def suspend_vmm(self, *, evict_daemon: bool = False) -> Dict[str, Any]:
        """Mode A Sleep: unmap VMM physical pages while keeping the VA
        reservation and close the client pipe lease. Optionally asks the daemon
        to unpin the evicted version so GPU memory drops to ~0 for a colocated
        RL trainer. Returns daemon eviction telemetry."""
        if not self.supports_vmm_hotswap:
            raise RuntimeError(
                "[weight_cache] suspend_vmm requires an active vmm_fd zero-copy load"
            )
        assert isinstance(self._active_transport, VmmFdTransport)
        self._active_transport.suspend_vmm()
        telemetry = {
            "evicted_count": 0,
            "released_allocs": 0,
            "remaining_leases": 0,
            "live_cache_bytes": 0,
        }
        if (
            evict_daemon
            and self._active_device_config is not None
            and self._active_spec is not None
            and self._active_manifest is not None
        ):
            path = self._socket_path(self._active_device_config)
            reply = self._ask(
                path,
                {
                    "type": "evict",
                    "tag": self._active_spec.digest(),
                    "version": self._active_manifest.version,
                },
            )
            if reply is None or reply.get("status") != "ok":
                raise RuntimeError(
                    f"[weight_cache] daemon evict after suspend_vmm at {path} failed: {reply!r}"
                )
            telemetry["evicted_count"] = int(reply.get("evicted_count", 0))
            telemetry["released_allocs"] = int(reply.get("released_allocs", 0))
            telemetry["remaining_leases"] = int(reply.get("active_leases", 0))
            telemetry["live_cache_bytes"] = int(reply.get("live_bytes", 0))
        return telemetry

    def prepare_hotswap(
        self,
        *,
        model: Optional[nn.Module] = None,
        runner: Optional[Any] = None,
        draft_worker: Optional[Any] = None,
        target_version: Optional[str] = None,
        allow_delta: bool = True,
    ) -> PreparedRunnerHotswap:
        """Stage a same-VA VMM hot-swap BEFORE Vote 1 (zero side effects).

        Queries the daemon for the visible (or requested) version, validates
        ``spec_digest``, ``policy_digest``, derived caches, ``expert_map``, and
        ``layout_digest``, and fetches new allocation FDs + a new pipe lease
        without touching the live mapping or closing the existing lease.
        """
        from .hotswap import (
            check_hotswap_derived_caches,
            diff_manifest_hotswap,
            preflight_hotswap_expert_map,
        )
        from .snapshot_loader import SNAPSHOT_POLICY_DIGEST

        if not self.supports_vmm_hotswap:
            raise RuntimeError(
                "[weight_cache] hot-swap requires an active vmm_fd zero-copy load"
            )
        assert isinstance(self._active_transport, VmmFdTransport)
        assert self._active_manifest is not None
        assert self._active_device_config is not None
        assert self._active_spec is not None

        active_model = model
        if active_model is None and self._active_model_ref is not None:
            active_model = self._active_model_ref()
        if active_model is not None:
            derived_err = check_hotswap_derived_caches(
                active_model, runner=runner, draft_worker=draft_worker
            )
            if derived_err is not None:
                raise RuntimeError(
                    f"[weight_cache] hot-swap rejected: {derived_err}"
                )

        tag = self._active_spec.digest()
        group_tag = _group_tag(self._active_spec, shared=self._active_shared_marker)
        path = self._socket_path(self._active_device_config)
        req: Dict[str, Any] = {
            "type": "lookup",
            "tag": tag,
            "group_tag": group_tag,
        }
        if target_version is not None:
            req["version"] = target_version
        role = getattr(self._active_spec, "role", None)
        if role is not None:
            req["role"] = role
        reply = self._ask(path, req)
        if reply is None or reply.get("status") != "found":
            raise RuntimeError(
                f"[weight_cache] daemon at {path} has no ready version for hot-swap: {reply!r}"
            )
        if reply.get("transport") != VMM_FD_BACKEND:
            raise RuntimeError(
                f"[weight_cache] daemon at {path} serves transport={reply.get('transport')!r}, "
                "expected 'vmm_fd' for runtime hot-swap"
            )
        new_manifest = msgspec.msgpack.decode(reply["manifest"], type=SnapshotManifest)
        if new_manifest.spec_digest != tag:
            raise RuntimeError(
                f"[weight_cache] hot-swap spec_digest mismatch: "
                f"daemon={new_manifest.spec_digest}, engine={tag}"
            )
        if new_manifest.policy_digest != SNAPSHOT_POLICY_DIGEST:
            raise RuntimeError(
                "[weight_cache] hot-swap policy_digest mismatch"
            )

        pinned = self._active_transport.pinned_layout
        assert pinned is not None
        diff = diff_manifest_hotswap(
            self._active_manifest, new_manifest, pinned_layout=pinned
        )
        include_expert_map = self._active_spec.role != "draft"
        expert_map_tensor = preflight_hotswap_expert_map(
            new_manifest,
            include_expert_map=include_expert_map,
            allow_expert_map_change=True,
        )
        version_changed = new_manifest.version != self._active_manifest.version

        # Delta fetch is selected strictly by physical pool alloc_id equality
        # (never by content digest alone, since the daemon may have allocated
        # fresh handles for unchanged blocks). Waking from Sleep always fetches
        # all allocations because all pages were unmapped.
        alloc_indices: Optional[List[int]] = None
        daemon_alloc_ids = reply.get("alloc_ids")
        daemon_instance_id = reply.get("daemon_instance_id")
        active_alloc_ids = self._active_transport.alloc_ids
        active_instance_id = self._active_transport.daemon_instance_id
        if (
            allow_delta
            and not self._active_transport.is_suspended
            and isinstance(daemon_alloc_ids, list)
            and daemon_instance_id is not None
            and daemon_instance_id == active_instance_id
            and active_alloc_ids is not None
            and len(daemon_alloc_ids) == len(active_alloc_ids) == len(pinned.alloc_sizes)
        ):
            changed_allocs = [
                i
                for i, (old_aid, new_aid) in enumerate(
                    zip(active_alloc_ids, daemon_alloc_ids)
                )
                if int(old_aid) != int(new_aid)
            ]
            if len(changed_allocs) < len(pinned.alloc_sizes):
                alloc_indices = changed_allocs

        request_fn = functools.partial(
            self._open_fetch,
            path,
            tag,
            new_manifest.version,
            alloc_indices=alloc_indices,
            request_lease=True,
        )
        vmm_swap = self._active_transport.prepare_hotswap_fetch(
            request_fn,
            manifest=new_manifest,
            device=self._active_device_config.device,
        )
        return PreparedRunnerHotswap(
            manifest=new_manifest,
            diff=diff,
            vmm_swap=vmm_swap,
            version_changed=version_changed,
            need_graph_recapture=diff.need_graph_recapture,
            expert_map_tensor=expert_map_tensor,
            is_eplb_only_swap=diff.is_eplb_only_swap,
        )

    def apply_hotswap(
        self,
        prepared: PreparedRunnerHotswap,
        *,
        model: Optional[nn.Module] = None,
    ) -> None:
        """All rank-local failable work BEFORE Vote 2:
        1. VMM remap + in-place private/host .copy_()
        2. Plain Python attribute ops (including construction-default restoration)
        3. Real validator.validate() / digest verification + conditional expert_map adopt.

        Running every rank-local check before Vote 2 guarantees that no rank
        can diverge into a post-Vote-2 cross-rank collective (e.g. CUDA Graph
        warmup barrier) while a peer fails local verification.
        """
        from .hotswap import (
            apply_manifest_plain_ops,
            validate_post_hotswap,
        )

        assert isinstance(self._active_transport, VmmFdTransport)
        self._active_transport.apply_hotswap(prepared.vmm_swap)

        active_model = model
        if active_model is None and self._active_model_ref is not None:
            active_model = self._active_model_ref()
        assert self._active_device_config is not None
        assert self._active_storages is not None

        if active_model is not None:
            if prepared.diff.ops_changed:
                apply_manifest_plain_ops(
                    active_model,
                    prepared.manifest,
                    device=self._active_device_config.device,
                    old_manifest=self._active_manifest,
                    baseline_values=self._active_baseline_plain_values,
                )
            include_expert_map = (
                self._active_spec is None or self._active_spec.role != "draft"
            )
            validate_post_hotswap(
                active_model,
                self._active_storages,
                prepared.manifest,
                constructed=self._active_constructed,
                expert_map_tensor=prepared.expert_map_tensor,
                include_expert_map=include_expert_map,
            )
            from .hotswap import refresh_hotswap_local_derived_caches

            _, prepared.dcp_refresh_plan = refresh_hotswap_local_derived_caches(
                active_model,
                storages=self._active_storages,
                manifest=prepared.manifest,
                return_dcp_plan=True,
            )

    def post_remap_sync(
        self,
        prepared: PreparedRunnerHotswap,
        *,
        model: Optional[nn.Module] = None,
    ) -> None:
        """Cross-rank derived cache refresh AFTER Vote 2 consensus."""
        from .hotswap import refresh_hotswap_derived_caches

        active_model = model
        if active_model is None and self._active_model_ref is not None:
            active_model = self._active_model_ref()
        try:
            if active_model is not None:
                refresh_hotswap_derived_caches(
                    active_model,
                    storages=self._active_storages,
                    manifest=prepared.manifest,
                    include_local=False,
                    prepared_dcp_plan=prepared.dcp_refresh_plan,
                )
        finally:
            prepared.dcp_refresh_plan = None

    def commit_hotswap(self, prepared: PreparedRunnerHotswap) -> None:
        """Finalize after Vote 3: release old lease FD and advance active manifest."""
        assert isinstance(self._active_transport, VmmFdTransport)
        prepared.dcp_refresh_plan = None
        self._active_transport.commit_hotswap(prepared.vmm_swap)
        self._active_manifest = prepared.manifest
        if self._served:
            self._served["version"] = prepared.manifest.version

    def abort_hotswap(self, prepared: PreparedRunnerHotswap) -> None:
        """Abort a staged hot-swap before or after failure (closes unconsumed FDs)."""
        prepared.dcp_refresh_plan = None
        prepared.vmm_swap.abort()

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
