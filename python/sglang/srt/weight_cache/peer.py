# SPDX-License-Identifier: Apache-2.0
"""A running engine as a snapshot source (#50943 B5), and the transport that
copies its weights to a peer: over Mooncake's TransferEngine, or over NCCL
(#50943 A3).

Seed: an engine started with
``--remote-instance-weight-loader-start-seed-via-transfer-engine`` loads its
checkpoint and, before its post-load steps and first forward pass, exports and
publishes that load. Each rank registers its storages with its TransferEngine
and stages its manifest in the registry that the engine process keeps, next to
the engine-info bootstrap server's per-rank info. The published storages are
the seed's own weights: they are read-only while the version is published, and
the seed withdraws it before it writes them (D2).

Fork: ``--load-format remote_instance`` with the ``transfer_engine``, the
``nccl`` or the ``nixl`` backend asks the seed for the snapshot of its own
LoadSpec. On a hit every rank gets a copy of its storages, installs them
without post-processing and validates them against the seed's attestation.
Over the transfer engine and over NIXL the fork reads them out of the seed's
memory; over NCCL the seed's rank broadcasts them to the fork's rank, in a
group of two named for the transfer, once every rank of the fork holds a
lease. While the seed is loading, the fork waits for it. A seed that publishes
no snapshot for this load (an older engine, a model the snapshot policy sends
to the checkpoint, another launch configuration) is read as before, over the
transfer engine or NCCL: parameter by parameter, followed by the fork's own
post-processing, unless the seed publishes this model under another dtype,
quantization or layout, which the old way would copy into tensors that do not
fit. A seed that publishes a snapshot serves those forks too, from the same
registered memory, and goes on doing so after it withdrew its snapshot.

Seed and fork name the checkpoint the same way: the same path on a file system
they share, or the same repository and revision.
"""

from __future__ import annotations

import base64
import logging
import socket
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import msgspec
import requests
import torch
from torch import nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig

from .protocol import post_load_packings
from .schema import LoadSpec, SnapshotManifest, StorageMeta
from .snapshot_loader import (
    SNAPSHOT_POLICY_DIGEST,
    Found,
    Pending,
    SnapshotLoader,
    WeightsOrigin,
)
from .transport import WeightTransport

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

# Of the questions a fork asks a seed and of their answers. A fork reads a seed
# of another protocol the way it reads one that publishes no snapshot.
PEER_PROTOCOL = 1


SOURCE_KIND = "peer"
SOURCE_FORMAT = 1
_BACKEND = "mooncake"
_NIXL_READ_S = 600.0  # a fork's read of every storage over NIXL
# After a NIXL read failed, how long its posted transfers may take to stop.
_NIXL_SETTLE_S = 30.0
# How long a fork waits, after its storages arrived, for the seed's answers to
# the two requests that had it build the group and send.
_NCCL_ANSWER_S = 60.0
# How long a fork's rank waits to join its seed rank's NCCL group.
_NCCL_JOIN_S = 300.0

# How long one fetch may take before the seed stops waiting for it: a fork that
# died must not keep the seed's weights read-only.
_LEASE_S = 900.0
# How long a fork waits for a seed that is loading.
_PENDING_WAIT_S = 600.0
_HTTP_TIMEOUT_S = 10.0
# A fork reads through one registered buffer of at most this size (or of its
# largest storage): registering memory costs as much for a small region as for
# a large one, about 14 ms on a B200 node, and a model has a thousand storages.
_STAGING_BYTES = 4 << 30
# The fork's questions, as the seed's HTTP server passes them on.
FORK_ACTIONS = frozenset({"lookup", "lease", "release"})
VALID_SEED_TRANSPORTS = frozenset({"transfer_engine", "nccl", "nixl"})


def seed_transports(server_args: Any = None) -> frozenset[str]:
    """Transports over which this engine publishes peer snapshots as a seed.

    Reads ``--remote-instance-weight-loader-seed-transports`` and the legacy
    ``--remote-instance-weight-loader-start-seed-via-transfer-engine`` switch
    (plus ``SGLANG_WEIGHT_CACHE_PEER_NIXL`` when the legacy switch is on).
    Returns an empty frozenset when the engine is not a seed.
    """
    from sglang.srt.environ import envs

    if server_args is not None:
        cfg = server_args
    else:
        from sglang.srt.runtime_context import get_model

        try:
            cfg = get_model()
        except ValueError:
            return frozenset()

    enabled: set[str] = set()
    explicit = getattr(cfg, "remote_instance_weight_loader_seed_transports", None)
    if explicit:
        enabled.update(
            str(t).strip().lower() for t in explicit if str(t).strip().lower() in VALID_SEED_TRANSPORTS
        )
    if getattr(
        cfg, "remote_instance_weight_loader_start_seed_via_transfer_engine", False
    ):
        enabled.update(("transfer_engine", "nccl"))
        if envs.SGLANG_WEIGHT_CACHE_PEER_NIXL.get():
            enabled.add("nixl")
    return frozenset(enabled)


def is_peer_seed(server_args: Any = None) -> bool:
    """Whether this engine is configured to publish peer weight snapshots."""
    return bool(seed_transports(server_args))


class PeerRegistry:
    """What a seed's ranks published, kept in the seed's engine process.

    A version is staged rank by rank, becomes visible when the leader commits
    it under its group tag, and is hidden for good once revoked. A fork takes a
    lease for the time of one fetch; no lease is given on a version that is not
    visible, so a seed that revoked its version only waits for the leases
    already out.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._manifests: Dict[Tuple[str, str], bytes] = {}  # (tag, version)
        # The layouts of the loads this seed serves (each rank's), which a fork
        # must match to read it the old way: kept after a withdrawal, as the
        # seed goes on serving its parameters.
        self._wires: Dict[str, Dict[str, Any]] = {}  # tag -> wire
        self._committed: Dict[str, str] = {}  # group tag -> version
        self._revoked: set = set()  # (group tag, version)
        self._leases: Dict[str, Tuple[str, float]] = {}  # lease -> (version, until)
        self._publishing = 0  # owners that are loading and will publish

    def begin(self) -> None:
        with self._lock:
            self._publishing += 1

    def settle(self) -> None:
        with self._lock:
            self._publishing = max(self._publishing - 1, 0)

    def stage(self, tag: str, version: str, manifest: bytes) -> None:
        try:
            wire = msgspec.msgpack.decode(manifest, type=SnapshotManifest).source.get(
                "wire"
            )
        except Exception:
            wire = None
        with self._lock:
            self._manifests[(tag, version)] = manifest
            if isinstance(wire, dict):
                self._wires[tag] = wire

    def announce(self, group_tag: str, version: str) -> None:
        with self._lock:
            if (group_tag, version) in self._revoked:
                raise RuntimeError(f"snapshot version {version} was revoked")
            if self._committed.setdefault(group_tag, version) != version:
                raise RuntimeError(
                    f"another version is published for this load: "
                    f"{self._committed[group_tag]}"
                )

    def retract(self, group_tag: str, version: str) -> None:
        with self._lock:
            self._revoked.add((group_tag, version))
            if self._committed.get(group_tag) == version:
                del self._committed[group_tag]

    def withdraw(self, tag: str, version: str) -> None:
        with self._lock:
            self._manifests.pop((tag, version), None)

    def serving_wires(self) -> List[Dict[str, Any]]:
        """The layouts of the loads this seed serves (see _wire), whether or
        not it still publishes them."""
        with self._lock:
            wires = list(self._wires.values())
        unique = {msgspec.json.encode(w, order="sorted"): w for w in wires}
        return [unique[key] for key in sorted(unique)]

    def lookup(self, tag: str, group_tag: str) -> Tuple[str, Optional[bytes]]:
        """("found", this rank's manifest), ("pending", None) while an owner
        is loading, or ("miss", None)."""
        with self._lock:
            version = self._committed.get(group_tag)
            manifest = self._manifests.get((tag, version)) if version else None
            if manifest is not None:
                return "found", manifest
            return ("pending" if self._publishing else "miss"), None

    def lease(self, version: str, *, ttl: float = _LEASE_S) -> Optional[str]:
        """A lease on ``version`` for one fetch, or None if it is not visible."""
        with self._lock:
            if version not in self._committed.values():
                return None
            lease = uuid.uuid4().hex
            self._leases[lease] = (version, time.monotonic() + ttl)
            return lease

    def release(self, lease: str) -> None:
        with self._lock:
            self._leases.pop(lease, None)

    def active_leases(self, version: str) -> int:
        now = time.monotonic()
        with self._lock:
            for lease in [k for k, (_, until) in self._leases.items() if until <= now]:
                del self._leases[lease]
            return sum(1 for held, _ in self._leases.values() if held == version)

    def handle(self, action: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        """One request, as the bootstrap server receives it."""
        if action == "begin":
            self.begin()
        elif action == "settle":
            self.settle()
        elif action == "stage":
            self.stage(
                fields["tag"], fields["version"], base64.b64decode(fields["manifest"])
            )
        elif action == "announce":
            self.announce(fields["group_tag"], fields["version"])
        elif action == "retract":
            self.retract(fields["group_tag"], fields["version"])
        elif action == "withdraw":
            self.withdraw(fields["tag"], fields["version"])
        elif action == "lookup":
            status, manifest = self.lookup(fields["tag"], fields["group_tag"])
            return {
                "protocol": PEER_PROTOCOL,
                "status": status,
                "manifest": (
                    None if manifest is None else base64.b64encode(manifest).decode()
                ),
                "wires": self.serving_wires(),
            }
        elif action == "lease":
            return {"protocol": PEER_PROTOCOL, "lease": self.lease(fields["version"])}
        elif action == "release":
            self.release(fields["lease"])
        elif action == "leases":
            return {"active": self.active_leases(fields["version"])}
        else:
            raise ValueError(f"not a snapshot registry action: {action!r}")
        return {}


class RegistryClient:
    """The registry as a seed's rank reaches it (the bootstrap server of its
    engine process) or as a fork does (the seed's HTTP server, which passes the
    fork's questions on). Tags carry the snapshot policy: a reader never finds
    a snapshot published under another one."""

    def __init__(
        self,
        url: str,
        *,
        method: str,
        headers: Optional[dict] = None,
    ):
        self._url, self._method, self._headers = url.rstrip("/"), method, headers
        self._policy = SNAPSHOT_POLICY_DIGEST.hex()[:16]

    def _tag(self, tag: str) -> str:
        return f"{self._policy}.{tag}"

    def _call(
        self, action: str, *, absent_ok: bool = False, **fields: Any
    ) -> Optional[Dict[str, Any]]:
        response = requests.request(
            self._method,
            f"{self._url}/{action}",
            json=fields,
            headers=self._headers,
            timeout=_HTTP_TIMEOUT_S,
        )
        if response.status_code == 404 and absent_ok:
            return None  # an engine without this registry
        if response.status_code != 200:
            raise RuntimeError(
                f"snapshot registry {action}: {response.status_code} "
                f"{response.text[:300]}"
            )
        return response.json()

    def begin(self) -> None:
        self._call("begin")

    def settle(self) -> None:
        self._call("settle")

    def stage(self, tag: str, version: str, manifest: bytes) -> None:
        self._call(
            "stage",
            tag=self._tag(tag),
            version=version,
            manifest=base64.b64encode(manifest).decode(),
        )

    def announce(self, group_tag: str, version: str) -> None:
        self._call("announce", group_tag=self._tag(group_tag), version=version)

    def retract(self, group_tag: str, version: str) -> None:
        self._call("retract", group_tag=self._tag(group_tag), version=version)

    def withdraw(self, tag: str, version: str) -> None:
        self._call("withdraw", tag=self._tag(tag), version=version)

    def lookup(self, tag: str, group_tag: str) -> Tuple[str, Optional[bytes]]:
        # Only a lookup may meet an engine without the registry (an older seed):
        # every other request goes to a registry that answered one.
        answer = self._call(
            "lookup",
            absent_ok=True,
            tag=self._tag(tag),
            group_tag=self._tag(group_tag),
        )
        if answer is None or answer.get("protocol") != PEER_PROTOCOL:
            return "miss", None  # read as a seed that publishes no snapshot
        manifest = answer.get("manifest")
        return answer["status"], (
            None if manifest is None else base64.b64decode(manifest)
        )

    def serving_wires(self) -> List[Dict[str, Any]]:
        """The layouts of the loads the seed serves; none from an engine that
        keeps no registry (it publishes nothing to compare with)."""
        answer = self._call(
            "lookup",
            absent_ok=True,
            tag=self._tag(""),
            group_tag=self._tag(""),
        )
        wires = None if answer is None else answer.get("wires")
        return (
            [w for w in wires if isinstance(w, dict)] if isinstance(wires, list) else []
        )

    def lease(self, version: str) -> str:
        answer = self._call("lease", version=version)
        if not answer.get("lease"):
            raise RuntimeError(
                f"the seed no longer publishes snapshot {version}: it was "
                "withdrawn after this fork found it"
            )
        return answer["lease"]

    def release(self, lease: str) -> None:
        self._call("release", lease=lease)

    def active_leases(self, version: str) -> int:
        return int(self._call("leases", version=version)["active"])


def seed_registry() -> RegistryClient:
    """The registry of this engine, for one of its ranks: the bootstrap server
    runs on the head node (node_rank 0)."""
    from sglang.srt.runtime_context import get_model, get_parallel
    from sglang.srt.utils.network import NetworkAddress

    host = "127.0.0.1"
    if get_parallel().dist_init_addr:
        host = NetworkAddress.parse(get_parallel().dist_init_addr).resolved().host
    address = NetworkAddress(host, get_model().engine_info_bootstrap_port)
    return RegistryClient(f"{address.to_url()}/snapshot", method="PUT")


def fork_registry(load_config: LoadConfig) -> RegistryClient:
    """The registry of the seed this fork was pointed at."""
    from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
        _seed_admin_headers,
    )

    seed = (
        f"http://{load_config.remote_instance_weight_loader_seed_instance_ip}:"
        f"{load_config.remote_instance_weight_loader_seed_instance_service_port}"
    )
    return RegistryClient(
        f"{seed}/weight_snapshot",
        method="POST",
        headers=_seed_admin_headers(),
    )


# A load's layout, which decides the parameters a seed sends the old way, is its
# LoadSpec without the checkpoint's identity, rank and torch version: a fork
# whose layout differs (dtype, quantization, parallel layout, expert placement,
# kernels) would copy them into tensors that do not fit them.
_NOT_THE_WIRE = frozenset(
    {
        "checkpoint_id",
        "weight_files",
        "quant_files_hash",
        "tp_rank",
        "pp_rank",
        "moe_dp_rank",
        "moe_ep_rank",
        "torch_version",
    }
)


def _wire(spec: LoadSpec) -> Dict[str, Any]:
    fields = msgspec.to_builtins(spec)
    return {name: value for name, value in fields.items() if name not in _NOT_THE_WIRE}


def _wire_conflict(spec: LoadSpec, wires: List[Dict[str, Any]]) -> Optional[str]:
    """Why ``spec``'s rank cannot read, the old way, a seed that publishes
    ``wires``; None if it may (a seed that publishes nothing tells nothing)."""
    mine = _wire(spec)
    same_role = [
        w
        for w in wires
        if isinstance(w, dict)
        and (w.get("role"), w.get("draft_model_idx"))
        == (mine["role"], mine["draft_model_idx"])
    ]
    if not same_role or any(w == mine for w in same_role):
        return None
    theirs = same_role[0]
    differ = [
        f for f in sorted(mine.keys() | theirs.keys()) if theirs.get(f) != mine.get(f)
    ]
    return (
        "[weight_cache] The seed loaded this model with another "
        + ", ".join(f"{f} ({theirs.get(f)!r}, here {mine.get(f)!r})" for f in differ)
        + ": its parameters would be copied into tensors that do not fit them. "
        "Start the fork with the seed's settings."
    )


_NIXL: Dict[str, Any] = {}  # this process's NIXL agent, made on first use


def _nixl_agent() -> Tuple[Any, str]:
    """This process's NIXL agent (UCX backend) and its name. Raises ImportError
    where NIXL is not installed, and what NIXL raised where it could not make
    the agent (each time: the first failure is kept)."""
    if "error" in _NIXL:
        # A fresh error each time: a kept one would keep its frames, and the
        # storages they hold, alive.
        kind, text = _NIXL["error"]
        raise (ImportError if kind == "ImportError" else RuntimeError)(text)
    if "agent" not in _NIXL:
        try:
            from nixl._api import nixl_agent, nixl_agent_config

            name = f"sglang-peer-{uuid.uuid4().hex}"
            _NIXL["agent"] = nixl_agent(name, nixl_agent_config(backends=["UCX"]))
        except Exception as e:
            kind = "ImportError" if isinstance(e, ImportError) else "RuntimeError"
            _NIXL["error"] = (kind, repr(e))
            raise
        _NIXL["name"] = name
    return _NIXL["agent"], _NIXL["name"]


def _nixl_kind(tensor: torch.Tensor) -> str:
    return "DRAM" if tensor.device.type == "cpu" else "VRAM"


def _nixl_device(tensor: torch.Tensor) -> int:
    return 0 if tensor.device.type == "cpu" else int(tensor.device.index or 0)


# NIXL reads that failed and did not settle: their handles, registrations,
# remote agent and destination storages, kept because a transfer may still write.
_NIXL_UNSETTLED: List[Any] = []


class _UnsettledRead(RuntimeError):
    """A NIXL read failed and one of its transfers may still move bytes."""


def _nixl_settled(agent: Any, handles: List[Any]) -> bool:
    """Whether every posted transfer stopped (DONE or ERR) within _NIXL_SETTLE_S."""
    deadline = time.monotonic() + _NIXL_SETTLE_S
    for handle in handles:
        while True:
            try:
                state = agent.check_xfer_state(handle)
            except Exception:
                state = "PROC"  # unknown: it may still run
            if state in ("DONE", "ERR"):
                break
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
    return True


class PeerTransport(WeightTransport):
    """Copies a seed's storages to a fork, over Mooncake's TransferEngine or
    over NCCL.

    Owner: publish registers each storage where it is; nothing is copied, and
    a fork reads this memory at its fetch, so the owner's weights are shared
    until the version is withdrawn and the fetches in flight are over (drain).
    The transport keeps the published storages alive: the engine goes on
    starting up after it published, and a step that gives a module another
    tensor (a RoPE cache that grows) must not free what forks were told to read.
    A fork that asks over NCCL is sent the same storages (send).
    Reader: fetch holds a lease on the version and fills each storage's own
    allocation on this rank's device, then checks the digests. Over the
    transfer engine it reads the seed's regions through one registered buffer;
    with a ``link`` it has the seed broadcast them (NcclLink).
    """

    def __init__(
        self,
        engine: Any,
        session: str,
        registry: RegistryClient,
        *,
        extra_source: Optional[Callable[[], Dict[str, Any]]] = None,
        link: Optional[NcclLink] = None,
        nixl: bool = False,
        transports: Optional[frozenset[str]] = None,
    ):
        self._engine, self._session, self._registry = engine, session, registry
        self._nixl = nixl  # reader: reads the seed's regions over NIXL
        # Owner: which peer transports to publish over. None preserves the
        # legacy default (Mooncake TransferEngine + NCCL + opt-in NIXL env).
        self._seed_transports = transports
        self._nixl_registered: List[Any] = []  # owner: its NIXL registrations
        # Reader over NCCL: its lease and storages once every rank was admitted,
        # and the transfer id the ranks agreed on (admit).
        self._admitted: Optional[Tuple[str, Dict[str, torch.Tensor], torch.device]] = (
            None
        )
        self._transfer_id: Optional[str] = None
        # Owner: more fields of the manifest's source, computed at publish, so
        # that a failure there is one the owner's ranks vote on.
        self._extra_source = extra_source
        self._link = link  # reader: the seed sends over NCCL
        self._registered: List[int] = []  # owner: what it registered
        self._kept: Dict[str, torch.Tensor] = {}  # owner: what it published
        self._withdrawn = False  # owner: revoked, and no fetch is in flight
        self.version: Optional[str] = None  # owner: set once the version is minted

    @property
    def holds_memory(self) -> bool:
        """Owner: whether storages of this rank are registered or kept for readers."""
        return bool(self._registered or self._nixl_registered or self._kept)

    @property
    def zero_copy(self) -> bool:
        return False

    @property
    def owner_shares(self) -> bool:
        return True

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError(
                "No TransferEngine in this process: install "
                "mooncake-transfer-engine to seed or fork over transfer_engine"
            )
        return self._engine

    # ------------------------------------------------------------------ owner
    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        metas: Optional[Dict[str, StorageMeta]] = None,
    ) -> Dict[str, Any]:
        from sglang.srt.environ import envs

        transports = self._seed_transports
        if transports is None:
            transports = frozenset(
                {"transfer_engine", "nccl"}
                | ({"nixl"} if envs.SGLANG_WEIGHT_CACHE_PEER_NIXL.get() else set())
            )
        if not transports:
            raise RuntimeError("No peer seed transport enabled")
        use_te = "transfer_engine" in transports
        use_nixl = "nixl" in transports
        use_nccl = "nccl" in transports

        tic = time.perf_counter()
        regions: Dict[str, int] = {}
        if use_te:
            engine = self._require_engine()
            for name, storage in storages.items():
                address = storage.data_ptr() if storage.numel() else 0
                if address:
                    code = engine.register_memory(address, storage.numel())
                    if code != 0:
                        raise RuntimeError(
                            f"storage {name}: the TransferEngine could not register "
                            f"{storage.numel()} bytes (error {code})"
                        )
                    self._registered.append(address)
                regions[name] = address
        self._kept = dict(storages)
        over_nixl = (
            self._publish_nixl(storages, required=not (use_te or use_nccl))
            if use_nixl
            else None
        )
        enabled = [
            name
            for name, on in (
                ("transfer_engine", use_te),
                ("nccl", use_nccl),
                ("nixl", over_nixl is not None),
            )
            if on
        ]
        backend = (
            _BACKEND
            if use_te
            else ("nixl" if over_nixl is not None else "nccl")
        )
        logger.info(
            "[weight_cache] peer: published %d storages (%d bytes) over %s in %.1fs",
            len(storages),
            sum(t.numel() for t in storages.values()),
            ", ".join(enabled),
            time.perf_counter() - tic,
        )
        try:
            from sglang.srt.runtime_context import get_parallel

            seed_nnodes = int(getattr(get_parallel(), "nnodes", 1))
        except (ValueError, RuntimeError):
            seed_nnodes = 1
        return {
            "kind": SOURCE_KIND,
            "format": SOURCE_FORMAT,
            "backend": backend,
            "transports": enabled,
            "nnodes": seed_nnodes,
            **({"session": self._session, "regions": regions} if use_te else {}),
            **({"nixl": over_nixl} if over_nixl else {}),
            **(self._extra_source() if self._extra_source is not None else {}),
        }

    def _publish_nixl(
        self, storages: Dict[str, torch.Tensor], *, required: bool = False
    ) -> Optional[Dict]:
        """Owner: registers the published storages with this process's NIXL
        agent. Raises if ``required`` (NIXL is the only enabled seed transport);
        otherwise logs a warning so transfer_engine/nccl publication stands."""
        try:
            agent, name = _nixl_agent()
        except ImportError as e:
            if required:
                raise RuntimeError(
                    "NIXL seed transport requested but NIXL is not installed"
                ) from e
            return None
        except Exception as e:
            if required:
                raise RuntimeError(
                    f"NIXL seed transport requested but NIXL could not start: {e!r}"
                ) from e
            logger.warning(
                "[weight_cache] peer: NIXL is installed but could not start: "
                "forks cannot read this seed over NIXL",
                exc_info=True,
            )
            return None
        regions: Dict[str, List[int]] = {}
        try:
            for kind in ("VRAM", "DRAM"):
                chosen = [
                    (key, t)
                    for key, t in storages.items()
                    if t.numel() and _nixl_kind(t) == kind
                ]
                if not chosen:
                    continue
                self._nixl_registered.append(
                    agent.register_memory(
                        [
                            (t.data_ptr(), t.numel(), _nixl_device(t), "")
                            for _, t in chosen
                        ],
                        kind,
                    )
                )
                for key, t in chosen:
                    regions[key] = [t.data_ptr(), _nixl_device(t)]
            # Read after registering: the metadata names what this agent registered.
            metadata = agent.get_agent_metadata()
        except Exception as e:
            self._deregister_nixl()
            if required:
                raise RuntimeError(
                    f"NIXL seed transport could not register storages: {e!r}"
                ) from e
            logger.warning(
                "[weight_cache] peer: could not register the published storages "
                "with NIXL: forks cannot read this seed over NIXL",
                exc_info=True,
            )
            return None
        return {
            "agent": name,
            "metadata": base64.b64encode(bytes(metadata)).decode(),
            "regions": regions,
        }

    def drain(self, *, timeout: float) -> bool:
        if self.version is None:
            return True  # nothing was published through this transport
        deadline = time.monotonic() + timeout
        while self._registry.active_leases(self.version):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.2)
        self._withdrawn = True
        return True

    def close(self) -> None:
        # Reader: a rank admitted to a transfer it then did not make.
        admitted, self._admitted = self._admitted, None
        if admitted is not None:
            self._release(admitted[0])
        # No fork reads this seed over NIXL other than through its snapshot;
        # its registrations go before the tensors they name.
        self._deregister_nixl()
        # Nobody reads the published bytes any more: what the model replaced
        # since (a cache that grew, a weight an update rebound) may be freed.
        self._kept = {}
        if self._withdrawn:
            # Withdrawn, not discarded: no fork finds the version any more, and
            # none is reading it. The memory stays registered, because forks
            # that read this seed the old way go on reading its parameters
            # from it, as they do from a seed that never published a snapshot.
            return
        registered, self._registered = self._registered, []
        for address in registered:
            try:
                self._engine.unregister_memory(address)
            except Exception:
                logger.warning(
                    "[weight_cache] peer: could not unregister a storage",
                    exc_info=True,
                )

    def _deregister_nixl(self) -> None:
        nixl_registered, self._nixl_registered = self._nixl_registered, []
        for descs in nixl_registered:
            try:
                _nixl_agent()[0].deregister_memory(descs)
            except Exception:
                logger.warning(
                    "[weight_cache] peer: could not deregister from NIXL",
                    exc_info=True,
                )

    def send(self, *, group: Any, device: torch.device) -> Tuple[int, int]:
        """Owner: broadcasts what this rank published to the fork rank that
        shares ``group`` with it, and returns how many storages and bytes went.
        The order is the one the fork receives in (_wire_order): the group
        carries bytes, no names."""
        if not self._kept:
            raise RuntimeError("this rank no longer keeps the storages it published")
        names = _wire_order({name: t.numel() for name, t in self._kept.items()})
        for name in names:
            storage = self._kept[name]
            # The group sends from its device: a host storage goes through it.
            torch.distributed.broadcast(
                storage if storage.device == device else storage.to(device),
                src=0,
                group=group,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return len(names), sum(self._kept[name].numel() for name in names)

    # ----------------------------------------------------------------- reader
    def _plan(self, manifest: SnapshotManifest) -> Tuple[str, Any]:
        """How this reader reads ``manifest``'s storages, or why it cannot:
        ("nccl", None), ("nixl", the seed's NIXL info) or ("engine", (engine,
        session, regions))."""
        source = manifest.source
        over_nccl = self._link is not None
        if (
            source.get("kind") != SOURCE_KIND
            or source.get("format") != SOURCE_FORMAT
        ):
            raise RuntimeError(
                f"not a snapshot this peer transport reads: kind "
                f"{source.get('kind')!r}, format {source.get('format')!r}"
            )
        if any(meta.nbytes < 0 for meta in manifest.storages.values()):
            raise RuntimeError("a storage of the seed's snapshot has no size")
        published_transports = source.get("transports")
        if over_nccl:
            if (
                isinstance(published_transports, list)
                and "nccl" not in published_transports
            ):
                raise RuntimeError(
                    "the seed did not enable NCCL transport in "
                    "--remote-instance-weight-loader-seed-transports"
                )
            if self._link._dp_size > 1:
                raise ValueError(
                    "--remote-instance-weight-loader-backend nccl does not "
                    "support replicated --dp-size > 1; use transfer_engine or nixl"
                )
            seed_nnodes = int(source.get("nnodes", 1))
            if (self._link._nnodes > 1 or seed_nnodes > 1) and self._link._pp_size > 1:
                raise ValueError(
                    "--remote-instance-weight-loader-backend nccl does not "
                    "support multi-node --pp-size > 1 (non-head stage ranks "
                    "cannot bind the seed head address); use transfer_engine or nixl"
                )
            ports = self._link._ports
            if (
                not ports
                or self._link._shard_rank >= len(ports)
                or len(set(ports)) != len(ports)
            ):
                raise ValueError(
                    f"invalid --remote-instance-weight-loader-send-weights-group-ports "
                    f"{ports!r} for shard rank {self._link._shard_rank}"
                )
            return "nccl", None
        if self._nixl:
            nixl_info = source.get("nixl")
            if not isinstance(nixl_info, dict):
                raise RuntimeError(
                    "the seed published no NIXL regions: start it with "
                    "--remote-instance-weight-loader-seed-transports nixl "
                    "(or SGLANG_WEIGHT_CACHE_PEER_NIXL=1) and NIXL installed, "
                    "or read it over transfer_engine or nccl"
                )
            regions = nixl_info.get("regions")
            wanted = {name for name, meta in manifest.storages.items() if meta.nbytes}
            if not isinstance(regions, dict) or set(regions) != wanted:
                raise RuntimeError(
                    "the seed's NIXL regions are not the manifest's storages"
                )
            return "nixl", nixl_info
        if source.get("backend") != _BACKEND:
            raise RuntimeError(
                f"not a snapshot this peer transport reads: kind "
                f"{source.get('kind')!r}, format {source.get('format')!r}, "
                f"backend {source.get('backend')!r}"
            )
        engine = self._require_engine()
        regions, session = source.get("regions"), source.get("session")
        if not isinstance(regions, dict) or set(regions) != set(manifest.storages):
            raise RuntimeError("the seed's regions are not the manifest's storages")
        if not isinstance(session, str) or not session:
            raise RuntimeError("the seed's snapshot names no TransferEngine session")
        for name, meta in manifest.storages.items():
            if meta.nbytes and not regions[name]:
                raise RuntimeError(f"storage {name}: no region of {meta.nbytes} bytes")
        return "engine", (engine, session, regions)

    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        tic = time.perf_counter()
        admitted, self._admitted = self._admitted, None
        lease = None if admitted is None else admitted[0]
        unsettled = False
        try:
            how, details = self._plan(manifest)
            if admitted is not None:
                _, out, target = admitted
            else:
                target = self._target(device)
                lease = self._registry.lease(manifest.version)
                out = self._allocate(manifest, target)
            if how == "nccl":
                self._link.receive(
                    version=manifest.version,
                    out=out,
                    device=target,
                    transfer_id=self._transfer_id,
                )
            elif how == "nixl":
                self._read_nixl(details, out)
            else:
                self._read(*details, out, target)
        except _UnsettledRead:
            # A read may still copy the seed's memory: the lease keeps the seed
            # from writing it until the lease runs out.
            unsettled = True
            raise
        finally:
            if lease is not None and not unsettled:
                self._release(lease)
        _check_digests(out, manifest.storages)
        logger.info(
            "[weight_cache] peer: fetched %d storages (%d bytes) %s in %.1fs",
            len(out),
            sum(t.numel() for t in out.values()),
            {"nccl": "over nccl", "nixl": "over NIXL"}.get(
                how, "over the transfer engine"
            ),
            time.perf_counter() - tic,
        )
        return out

    @staticmethod
    def _target(device: torch.device) -> torch.device:
        # This rank's device, and its allocations, belong to the calling thread.
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        return target

    @staticmethod
    def _allocate(
        manifest: SnapshotManifest, target: torch.device
    ) -> Dict[str, torch.Tensor]:
        return {
            name: torch.empty(
                meta.nbytes,
                dtype=torch.uint8,
                device=target if meta.device != "cpu" else torch.device("cpu"),
            )
            for name, meta in manifest.storages.items()
        }

    def admit(
        self,
        *,
        manifest: SnapshotManifest,
        device: torch.device,
        group: Optional[GroupCoordinator],
    ) -> None:
        """Reader over NCCL, on every rank of the fork before its fetch: this
        rank takes its lease and allocates its storages, then every rank votes.
        No rank has the seed build a group, nor joins one, unless every rank
        was admitted: one refused after the others asked would leave them, and
        the seed's ranks, in groups it never joins. The ranks take the first
        rank's transfer id, which names the groups on both sides: one name per
        transfer, so that no retry meets a group an abandoned transfer left."""
        from .coordinator import Ballot, vote

        error, lease, out, target, mine = None, None, None, None, b""
        try:
            mine = f"fork-{uuid.uuid4().hex[:12]}".encode()
            self._plan(manifest)
            target = self._target(device)
            lease = self._registry.lease(manifest.version)
            out = self._allocate(manifest, target)
        except Exception as e:
            error = repr(e)
        try:
            ballots = vote(group=group, ballot=Ballot(error=error, payload=mine))
        except BaseException:
            if lease is not None:
                self._release(lease)
            raise
        self._admitted = (lease, out, target)
        self._transfer_id = ballots[0].payload.decode()

    def _release(self, lease: str) -> None:
        try:
            self._registry.release(lease)
        except Exception:  # the lease lapses on its own
            logger.warning(
                "[weight_cache] peer: could not release a lease", exc_info=True
            )

    @staticmethod
    def _read_nixl(info: Dict[str, Any], out: Dict[str, torch.Tensor]) -> None:
        """Reader: one NIXL READ per kind of memory, from the seed's regions into
        ``out``, which this rank allocated. What it set up is torn down once no
        posted transfer can still move bytes; if one may (it did not settle
        after a failure), all of it is kept for the life of the process, and
        _UnsettledRead says so."""
        agent, _ = _nixl_agent()
        remote = agent.add_remote_agent(base64.b64decode(info["metadata"]))
        regions = info["regions"]
        registered, handles = [], []
        settled = True
        try:
            for kind in ("VRAM", "DRAM"):
                names = [
                    name
                    for name, t in out.items()
                    if t.numel() and _nixl_kind(t) == kind
                ]
                if not names:
                    continue
                local = [
                    (out[n].data_ptr(), out[n].numel(), _nixl_device(out[n]))
                    for n in names
                ]
                registered.append(
                    agent.register_memory([(*d, "") for d in local], kind)
                )
                remote_regions = [
                    (int(regions[n][0]), out[n].numel(), int(regions[n][1]))
                    for n in names
                ]
                handle = agent.initialize_xfer(
                    "READ",
                    agent.get_xfer_descs(local, kind),
                    agent.get_xfer_descs(remote_regions, kind),
                    remote,
                )
                if not handle:
                    raise RuntimeError("NIXL could not prepare the read")
                handles.append(handle)
                if agent.transfer(handle) == "ERR":
                    raise RuntimeError("NIXL could not post the read")
            deadline = time.monotonic() + _NIXL_READ_S
            for handle in handles:
                while (state := agent.check_xfer_state(handle)) != "DONE":
                    if state == "ERR":
                        raise RuntimeError("NIXL failed to read the seed's storages")
                    if time.monotonic() > deadline:
                        raise RuntimeError(
                            f"NIXL did not read the seed's storages in "
                            f"{_NIXL_READ_S:g} s"
                        )
                    time.sleep(0.001)
        except BaseException as e:
            settled = _nixl_settled(agent, handles)
            if not settled:
                _NIXL_UNSETTLED.append((handles, registered, remote, out))
                raise _UnsettledRead(
                    f"{e!r}; a NIXL transfer of this read did not stop within "
                    f"{_NIXL_SETTLE_S:g} s: what it reads and writes is kept"
                ) from e
            raise
        finally:
            if settled:  # else all of it is kept (see above)
                for handle in handles:
                    try:
                        agent.release_xfer_handle(handle)
                    except Exception:
                        logger.warning(
                            "[weight_cache] peer: NIXL release", exc_info=True
                        )
                for descs in registered:
                    try:
                        agent.deregister_memory(descs)
                    except Exception:
                        logger.warning(
                            "[weight_cache] peer: NIXL deregister", exc_info=True
                        )
                try:
                    agent.remove_remote_agent(remote)
                except Exception:
                    logger.warning(
                        "[weight_cache] peer: NIXL remote agent", exc_info=True
                    )

    @staticmethod
    def _read(
        engine: Any,
        session: str,
        regions: Dict[str, int],
        out: Dict[str, torch.Tensor],
        target: torch.device,
    ) -> None:
        names = [name for name, tensor in out.items() if tensor.numel()]
        if not names:
            return
        sizes = [out[name].numel() for name in names]
        # Never more than the limit beside the model: a storage larger than
        # the buffer is read a piece at a time.
        capacity = min(sum(sizes), _STAGING_BYTES)
        staging = torch.empty(capacity, dtype=torch.uint8, device=target)
        base = staging.data_ptr()
        code = engine.register_memory(base, capacity)
        if code != 0:
            raise RuntimeError(
                f"the TransferEngine could not register {capacity} bytes "
                f"to read into (error {code})"
            )
        try:
            # (storage, offset in it, offset in the buffer, length)
            batch: List[Tuple[str, int, int, int]] = []
            used = 0

            def flush() -> None:
                code = engine.batch_transfer_sync_read(
                    session,
                    [base + at for _, _, at, _ in batch],
                    [regions[name] + start for name, start, _, _ in batch],
                    [length for _, _, _, length in batch],
                )
                if code < 0:
                    raise RuntimeError(
                        f"the TransferEngine could not read {len(batch)} regions "
                        f"from the seed at {session} (error {code})"
                    )
                for name, start, at, length in batch:
                    out[name][start : start + length].copy_(staging[at : at + length])
                # The next read lands in the buffer without passing a stream.
                if target.type == "cuda":
                    torch.cuda.synchronize(target)

            for name, size in zip(names, sizes):
                start = 0
                while start < size:
                    if used == capacity:
                        flush()
                        batch, used = [], 0
                    length = min(size - start, capacity - used)
                    batch.append((name, start, used, length))
                    start += length
                    used += length
            flush()
        finally:
            engine.unregister_memory(base)


def _wire_order(sizes: Dict[str, int]) -> List[str]:
    """The order in which a seed's rank sends its storages and a fork's rank
    receives them: by name, without the empty ones."""
    return sorted(name for name, size in sizes.items() if size)


class _Requests:
    """Requests to the seed that answer only once the fork has done its part
    (joined the group, received the storages): each runs in a thread, and
    ``settle`` raises what one of them raised."""

    def __init__(self) -> None:
        self._threads: List[threading.Thread] = []
        self._errors: List[BaseException] = []

    def start(self, request: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        def run() -> None:
            try:
                request(*args, **kwargs)
            except BaseException as e:
                self._errors.append(e)

        thread = threading.Thread(target=run, daemon=True)
        self._threads.append(thread)
        thread.start()

    def failure(self) -> Optional[BaseException]:
        """What a request raised so far, without waiting."""
        return self._errors[0] if self._errors else None

    def settle(self, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(max(deadline - time.monotonic(), 0.0))
        if self._errors:
            raise RuntimeError(
                f"the seed refused a request of this fork: {self._errors[0]!r}"
            )
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError(
                f"the seed did not answer a request of this fork within {timeout:.0f} s"
            )


def _refused_to_connect(error: Optional[BaseException]) -> bool:
    """Whether ``error`` is a connection the seed did not accept: a request
    that never reached it. A lost answer to one it took is not."""
    import urllib3

    while error is not None:
        if isinstance(error, urllib3.exceptions.NewConnectionError):
            return True
        if isinstance(error, requests.exceptions.ConnectionError) and error.args:
            reason = getattr(error.args[0], "reason", error.args[0])
            if isinstance(reason, urllib3.exceptions.NewConnectionError):
                return True
        error = error.__cause__ or error.__context__
    return False


def _post_while_starting(request: Callable[..., None], *args: Any, **kwargs: Any):
    """``request`` to a seed, again while the seed does not listen yet (its HTTP
    server comes up once it has loaded), for up to _PENDING_WAIT_S. A request
    the seed may have taken is not sent twice."""
    deadline = time.monotonic() + _PENDING_WAIT_S
    while True:
        try:
            return request(*args, **kwargs)
        except requests.exceptions.ConnectionError as e:
            if not _refused_to_connect(e) or time.monotonic() >= deadline:
                raise
            time.sleep(2.0)


class NcclLink:
    """A fork rank's side of an NCCL transfer: the group of two it shares with
    the seed rank of its (pp_rank, tp_rank) shard (the seed's rank is rank 0
    and sends), named for the transfer, and the two requests that have the seed
    build its side and send. Shard rank 0 (pp_rank == 0 and tp_rank == 0) makes
    them for every rank."""

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        gpu_id: int,
        pp_rank: Optional[int] = None,
        pp_size: Optional[int] = None,
        tp_size: Optional[int] = None,
        dp_size: Optional[int] = None,
        nnodes: Optional[int] = None,
    ):
        self._seed_ip = load_config.remote_instance_weight_loader_seed_instance_ip
        self._seed_port = (
            load_config.remote_instance_weight_loader_seed_instance_service_port
        )
        self._ports = load_config.remote_instance_weight_loader_send_weights_group_ports
        self._tp_rank = load_config.tp_rank
        self._gpu_id = gpu_id
        if (
            pp_rank is None
            or pp_size is None
            or tp_size is None
            or dp_size is None
            or nnodes is None
        ):
            from sglang.srt.runtime_context import get_parallel

            try:
                parallel = get_parallel()
                if pp_rank is None:
                    pp_rank = int(parallel.pp_rank)
                if pp_size is None:
                    pp_size = int(parallel.pp_size)
                if tp_size is None:
                    tp_size = int(parallel.tp_size)
                if dp_size is None:
                    dp_size = int(parallel.dp_size)
                if nnodes is None:
                    nnodes = int(getattr(parallel, "nnodes", 1))
            except (ValueError, RuntimeError):
                pp_rank = 0 if pp_rank is None else pp_rank
                pp_size = 1 if pp_size is None else pp_size
                tp_size = (
                    (len(self._ports) if self._ports else 1)
                    if tp_size is None
                    else tp_size
                )
                dp_size = 1 if dp_size is None else dp_size
                nnodes = 1 if nnodes is None else nnodes
        self._pp_rank = int(pp_rank)
        self._pp_size = int(pp_size)
        self._tp_size = int(tp_size)
        self._dp_size = int(dp_size)
        self._nnodes = int(nnodes)
        self._shard_rank = self._pp_rank * self._tp_size + self._tp_rank
        self._total_ranks = self._tp_size * self._pp_size

    def start_group(
        self, requests_: _Requests, client_id: str, *, until_up: bool = False
    ) -> None:
        """Has every rank of the seed build its side of the groups. The seed's
        ranks then wait in them for this fork's ranks. ``until_up``: ask again
        while the seed does not listen yet."""
        from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
            trigger_init_weights_send_group_for_remote_instance_request as ask,
        )

        if self._shard_rank == 0:
            args = (self._seed_ip, self._seed_port, self._ports, client_id)
            if until_up:
                requests_.start(_post_while_starting, ask, *args)
            else:
                requests_.start(ask, *args)

    def _join(self, transfer_id: str, device: torch.device) -> Any:
        """Joins this rank's group with the seed's rank, within _NCCL_JOIN_S;
        what a failed join set up is torn down."""
        import datetime

        from sglang.srt.utils import init_custom_process_group
        from sglang.srt.utils.device import is_npu

        port = self._ports[self._shard_rank]
        if device.type == "cuda":
            torch.cuda.set_device(device)
        group = None
        try:
            group = init_custom_process_group(
                backend="hccl" if is_npu() else "nccl",
                init_method=f"tcp://{self._seed_ip}:{port}",
                timeout=datetime.timedelta(seconds=_NCCL_JOIN_S),
                world_size=2,
                rank=1,
                group_name=f"send_weights_{transfer_id}_{port}_{self._shard_rank}",
                device_id=torch.device(device.type, self._gpu_id),
            )
            torch.distributed.barrier(group=group)
            return group
        except Exception as e:
            if group is not None:
                try:
                    torch.distributed.destroy_process_group(group)
                except Exception:
                    pass
            raise RuntimeError(
                f"could not join the seed's NCCL group of rank {self._shard_rank}: {e!r}"
            ) from e

    def receive(
        self,
        *,
        version: str,
        out: Dict[str, torch.Tensor],
        device: torch.device,
        transfer_id: Optional[str] = None,
    ) -> None:
        """Fills ``out`` with the storages of ``version`` that the seed's rank
        broadcasts. ``transfer_id``: the one every rank of the fork took
        (PeerTransport.admit)."""
        from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
            trigger_transferring_weights_request,
        )

        if transfer_id is None:
            from sglang.srt.utils.network import NetworkAddress

            transfer_id = NetworkAddress.resolve_host(socket.gethostname())
        asked = _Requests()
        self.start_group(asked, transfer_id)
        try:
            group = self._join(transfer_id, device)
        except Exception as e:
            refused = asked.failure()
            if refused is not None:
                raise RuntimeError(
                    f"the seed refused this fork's transfer: {refused!r}"
                ) from e
            raise
        try:
            if self._shard_rank == 0:
                asked.start(
                    trigger_transferring_weights_request,
                    self._seed_ip,
                    self._seed_port,
                    self._ports,
                    transfer_id,
                    snapshot_version=version,
                )
            for name in _wire_order({name: t.numel() for name, t in out.items()}):
                storage = out[name]
                if storage.device == device:
                    torch.distributed.broadcast(storage, src=0, group=group)
                else:  # a host storage arrives through the group's device
                    arrived = torch.empty(
                        storage.numel(), dtype=torch.uint8, device=device
                    )
                    torch.distributed.broadcast(arrived, src=0, group=group)
                    storage.copy_(arrived)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            torch.distributed.destroy_process_group(group)
        asked.settle(timeout=_NCCL_ANSWER_S)


def send_published(
    loader: Any, *, version: str, group: Any, device: torch.device
) -> Tuple[int, int]:
    """Seed: sends the snapshot ``version`` that this rank publishes to the fork
    rank on ``group`` (PeerTransport.send). Raises if this rank does not
    publish that version: a fork holds a lease on it from before it asked."""
    through = getattr(loader, "_published_through", None)
    if (
        not isinstance(loader, PeerSnapshotLoader)
        or through is None
        or loader.published_version != version
    ):
        raise RuntimeError(f"this engine does not publish snapshot {version[:12]}")
    tic = time.perf_counter()
    count, nbytes = through.send(group=group, device=device)
    logger.info(
        "[weight_cache] peer: sent %d storages (%d bytes) of snapshot %s over "
        "nccl in %.1fs",
        count,
        nbytes,
        version[:12],
        time.perf_counter() - tic,
    )
    return count, nbytes


def _check_digests(
    tensors: Dict[str, torch.Tensor], metas: Dict[str, StorageMeta]
) -> None:
    """A copy is checked against the digest the owner exported it with."""
    from .load_diff_format import storage_digests

    names = [
        name
        for name, meta in metas.items()
        if meta.digest is not None and tensors[name].numel()
    ]
    found = storage_digests([tensors[name] for name in names])
    wrong = [
        name
        for name, digest in zip(names, found)
        if metas[name].digest != f"blake3:{digest.hex()}"
    ]
    if wrong:
        raise RuntimeError(
            f"storages whose bytes are not what the seed exported: {wrong[:5]}"
        )


def _launch_pp_size() -> int:
    """The engine's pipeline stages, also from inside a draft model's load,
    whose context has a single stage."""
    from sglang.srt.runtime_context import get_parallel, get_server_args

    try:
        launched = int(get_server_args().pp_size)
    except Exception:
        launched = 1
    return max(launched, get_parallel().pp_size)


class PeerSnapshotLoader(SnapshotLoader):
    """A seed (``owner``) that publishes its checkpoint load to forks, or a
    fork that reads a seed's snapshot."""

    def __init__(self, load_config: LoadConfig, *, owner: bool = False):
        super().__init__(load_config, owner=owner, max_pending_wait=_PENDING_WAIT_S)
        self._engine = load_config.remote_instance_weight_loader_transfer_engine
        self._session = (
            load_config.remote_instance_weight_loader_transfer_engine_session_id or ""
        )
        self._published_through: Optional[PeerTransport] = None
        self._announced = False  # this rank told the registry that it is loading
        self._waits_for_seed = False  # fork: said once that its seed is not up
        self._over_nccl = load_config.remote_instance_weight_loader_backend == "nccl"
        self._over_nixl = load_config.remote_instance_weight_loader_backend == "nixl"
        self._legacy = None
        # Fork over NIXL without NIXL: said at the lookup, which every rank
        # votes on, not here, where one rank alone would stop before the vote.
        self._nixl_missing: Optional[str] = None
        if owner:
            self._registry = seed_registry()
        else:
            from sglang.srt.model_loader.loader import RemoteInstanceModelLoader

            self._registry = fork_registry(load_config)
            if self._over_nixl:
                try:
                    import nixl._api  # noqa: F401
                except ImportError as e:
                    self._nixl_missing = (
                        "--remote-instance-weight-loader-backend nixl needs NIXL "
                        f"(pip install nixl) in the fork's environment: {e!r}"
                    )
            # What reads a seed that publishes no snapshot; built now, so that
            # what it refuses is refused before anything is asked of the seed.
            self._legacy = RemoteInstanceModelLoader(load_config)

    def download_model(self, model_config: "ModelConfig") -> None:
        pass  # a seed's checkpoint load downloads through its own loader

    @property
    def transfer_kind(self) -> str:
        """How a fork moves the seed's bytes; the ranks of a load agree on it."""
        return (
            ""
            if self._owner
            else str(self.load_config.remote_instance_weight_loader_backend)
        )

    @property
    def remote_instance_transfer_engine_weight_info(self):
        """Fork that read its seed the old way: what that load registered."""
        legacy = self._legacy
        return (
            None
            if legacy is None
            else legacy.remote_instance_transfer_engine_weight_info
        )

    # ----------------------------------------------------------------- reader
    def lookup(self, *, spec: LoadSpec, device_config: DeviceConfig, **kwargs):
        if self._nixl_missing is not None:
            raise ValueError(self._nixl_missing)
        return super().lookup(spec=spec, device_config=device_config, **kwargs)

    def _find(
        self, *, tag: str, group_tag: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        if self._owner:
            return None  # a seed loads its checkpoint
        try:
            status, manifest = self._registry.lookup(tag, group_tag)
        except requests.exceptions.ConnectionError:
            # A seed's HTTP server listens once the seed has loaded: a fork
            # started beside its seed waits for it (lookup's time limit).
            if not self._waits_for_seed:
                self._waits_for_seed = True
                logger.info(
                    "[weight_cache] The seed does not answer yet: waiting for "
                    "it for up to %d s",
                    _PENDING_WAIT_S,
                )
            return Pending(retry_after=2.0)
        if status == "pending":
            return Pending(retry_after=2.0)
        if status != "found" or manifest is None:
            return None
        link = None
        if self._over_nccl:
            link = NcclLink(self.load_config, gpu_id=device_config.gpu_id)
        return Found(
            msgspec.msgpack.decode(manifest, type=SnapshotManifest),
            PeerTransport(
                self._engine,
                self._session,
                self._registry,
                link=link,
                nixl=self._over_nixl,
            ),
        )

    def _source_refusal(self, *, spec: LoadSpec) -> Optional[str]:
        if self._owner:
            return None  # a seed publishes only under settings a snapshot takes
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            peer_snapshot_conflict,
        )

        # A fork under such settings reads its seed the old way, as that seed's
        # LoadSpec does not tell them apart.
        return peer_snapshot_conflict()

    def _preflight(
        self, *, model_config: "ModelConfig", manifest: SnapshotManifest
    ) -> None:
        super()._preflight(model_config=model_config, manifest=manifest)
        # The kernels that re-lay weights out at load time must be the seed's:
        # an installed weight is in the seed's layout.
        skeleton, _ = self._prepared_snapshot
        theirs = manifest.source.get("packings")
        if not isinstance(theirs, dict):
            raise RuntimeError("[weight_cache] The seed's snapshot names no packings")
        mine = post_load_packings(skeleton)
        differ = sorted(
            name
            for name in mine.keys() | theirs.keys()
            if mine.get(name) != theirs.get(name)
        )
        if differ:
            raise RuntimeError(
                f"[weight_cache] This engine's kernels lay out {len(differ)} "
                f"weight(s) other than the seed's did, e.g. {differ[:5]}: start "
                f"both with the same kernel libraries and settings."
            )

    def _load_raw(
        self, *, model_config: "ModelConfig", device_config: DeviceConfig
    ) -> nn.Module:
        if self._owner:
            return super()._load_raw(
                model_config=model_config, device_config=device_config
            )
        logger.info(
            "[weight_cache] The seed publishes no snapshot for this load: "
            "copying its parameters and post-processing them here"
        )
        return self._read_the_old_way(
            model_config=model_config, device_config=device_config
        )

    def _check_layout(
        self, *, model_config: "ModelConfig", device_config: DeviceConfig
    ) -> None:
        """Refuses to read the seed the old way where it serves this model
        under another layout (_wire_conflict), on every path that reads it so.
        Every rank asks and decides alike, before the first rank asks the seed
        for anything else. A seed without the registry (an older engine) tells
        nothing, and is read as before."""
        from .config import build_load_spec

        try:
            wires = self._registry.serving_wires()
        except Exception as e:
            logger.warning(
                "[weight_cache] Could not ask the seed which layouts it serves "
                "(%s): reading it the old way unchecked",
                e,
            )
            return
        if not wires:
            return
        spec = build_load_spec(
            model_config,
            checkpoint_id="-",  # not part of the layout
            device=device_config.device,
            draft_model_idx=self.load_config.draft_model_idx,
        )
        refusal = _wire_conflict(spec, wires)
        if refusal is not None:
            raise RuntimeError(refusal)

    def _read_the_old_way(
        self,
        *,
        model_config: "ModelConfig",
        device_config: DeviceConfig,
        ask_for_groups: bool = True,
    ) -> nn.Module:
        """``ask_for_groups``: over nccl, have the seed build its side first; a
        caller that asks for them itself (the exported get_model) passes False."""
        if self._over_nixl:
            raise RuntimeError(
                "[weight_cache] This fork reads its seed over NIXL, which reads "
                "only a seed's snapshot, and the seed publishes none for this "
                "load: read it over transfer_engine or nccl, or load the checkpoint."
            )
        self._check_layout(model_config=model_config, device_config=device_config)
        if not self._over_nccl and _launch_pp_size() > 1:
            # Legacy transfer_engine bootstrap metadata is keyed by tp_rank
            # only, so PP > 1 stages overwrite each other; require a snapshot hit.
            raise ValueError(
                "--remote-instance-weight-loader-backend transfer_engine reads a "
                "seed the old way only with --pp-size 1 (PP > 1 requires a "
                "snapshot hit)"
            )
        if self._over_nccl and ask_for_groups:
            from sglang.srt.runtime_context import get_parallel
            from sglang.srt.utils.network import NetworkAddress

            try:
                dp_size = int(get_parallel().dp_size)
            except (ValueError, RuntimeError):
                dp_size = 1
            if dp_size > 1:
                raise ValueError(
                    "--remote-instance-weight-loader-backend nccl does not "
                    "support replicated --dp-size > 1; use transfer_engine or nixl"
                )
            if _launch_pp_size() > 1:
                # Each stage's first TP rank would ask for the same groups.
                raise ValueError(
                    "--remote-instance-weight-loader-backend nccl reads a seed "
                    "the old way only with --pp-size 1"
                )
            # The seed's ranks build their side of the groups while this fork
            # builds its model, as they did when the engine asked at the start
            # of its load. Nothing waits for the answer: the old path does not.
            NcclLink(self.load_config, gpu_id=device_config.gpu_id).start_group(
                _Requests(),
                NetworkAddress.resolve_host(socket.gethostname()),
                until_up=True,
            )
        return self._legacy.load_model(
            model_config=model_config, device_config=device_config
        )

    def _load_snapshot(self, *, device_config: DeviceConfig):
        if self._over_nccl and self._transport is not None:
            self._transport.admit(
                manifest=self._manifest,
                device=device_config.device,
                group=self._prepared_group,
            )
        return super()._load_snapshot(device_config=device_config)

    def load_model(
        self, *, model_config: "ModelConfig", device_config: DeviceConfig
    ) -> nn.Module:
        if not self._owner and not self._ready_for_load:
            # A caller that coordinates no snapshot load (the exported
            # get_model helper) reads the seed the old way, as it always did:
            # such a caller asks the seed for the groups itself.
            self.origin, self.has_shared_weights = WeightsOrigin.RAW, False
            return self._read_the_old_way(
                model_config=model_config,
                device_config=device_config,
                ask_for_groups=False,
            )
        tic = time.perf_counter()
        manifest, group = self._manifest, self._prepared_group
        # The ranks agreed that this seed loads its checkpoint and may publish
        # it: its leader says so to the forks that ask in the meantime.
        if (
            self._owner
            and self._ready_for_load
            and self._publish_rejection is None
            and (group is None or group.rank_in_group == 0)
        ):
            self._announce_loading()
        model = super().load_model(
            model_config=model_config, device_config=device_config
        )
        if manifest is not None:
            logger.info(
                "[weight_cache] Installed the seed's snapshot (version=%s, "
                "origin=%s), total=%.2fs",
                manifest.version[:12],
                self.origin.value,
                time.perf_counter() - tic,
            )
        return model

    # ------------------------------------------------------------------ owner
    def owner_transport(self, *, model: nn.Module) -> Optional[WeightTransport]:
        spec = self._prepared_spec

        def extra() -> Dict[str, Any]:
            return {
                "packings": post_load_packings(model),
                # What a fork that misses this snapshot must match to read
                # this seed the old way.
                "wire": None if spec is None else _wire(spec),
            }

        transports = seed_transports() or None
        self._published_through = PeerTransport(
            self._engine,
            self._session,
            self._registry,
            extra_source=extra,
            transports=transports,
        )
        return self._published_through

    def publish_snapshot(self, *, exported, transport, group):
        try:
            return super().publish_snapshot(
                exported=exported, transport=transport, group=group
            )
        except BaseException:
            # A seed serves on after a publication that failed. If its memory
            # is no longer registered, nothing of this load is published and
            # no fork can read it: its weights are its own.
            through = self._published_through
            if through is None or not through.holds_memory:
                self.has_shared_weights = False
            raise
        finally:
            self._settle_loading()

    def skip_publication(self) -> None:
        self._settle_loading()

    def close(self) -> None:
        self._settle_loading()
        super().close()

    def _announce_loading(self) -> None:
        # A courtesy to forks, before the load's vote: nothing here may raise.
        try:
            self._registry.begin()
            self._announced = True
        except Exception:
            logger.warning(
                "[weight_cache] Could not reach this seed's snapshot registry",
                exc_info=True,
            )

    def _settle_loading(self) -> None:
        announced, self._announced = getattr(self, "_announced", False), False
        if announced:
            try:
                self._registry.settle()
            except Exception:
                logger.warning(
                    "[weight_cache] Could not reach this seed's snapshot registry",
                    exc_info=True,
                )

    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        if self._published_through is not None:
            self._published_through.version = manifest.version
        self._registry.stage(tag, manifest.version, msgspec.msgpack.encode(manifest))

    def _announce(self, *, tag: str, version: str) -> None:
        self._registry.announce(tag, version)

    def _retract(self, *, tag: str, version: str) -> None:
        self._registry.retract(tag, version)

    def _withdraw(self, *, tag: str, manifest: SnapshotManifest) -> None:
        self._registry.withdraw(tag, manifest.version)
