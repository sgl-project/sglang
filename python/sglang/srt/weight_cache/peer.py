# SPDX-License-Identifier: Apache-2.0
"""Daemon-to-daemon weight shard transfer.

A daemon that already holds a checkpoint's weights on device can serve them to
another daemon, so the second one does not have to read the checkpoint from
disk. The two daemons need not share a layout: a TP=2 source can serve a TP=4
destination, which is what makes this the transport under resharding.

What crosses the socket is *access*, not a copy: the source exports the driver
allocation holding the requested tensor as a POSIX file descriptor, and the
destination maps it. Slicing out the region it actually wants is then ordinary
tensor indexing on the mapped view, so arbitrary strided sub-regions cost
nothing extra here and are not re-implemented as wire format.

Only ``vmm_fd`` can serve a peer. torch_ipc handles are CUDA IPC handles bound
to the exporting process, not descriptors, so ``export_region`` refuses there.

The source keeps ownership: the destination copies what it needs into its own
memory while the mapping is alive, then drops the mapping. Nothing here hands
out a reference that outlives the fetch.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import socket
import uuid
from typing import Any, Dict, Iterator, Mapping, Optional

import msgspec
import torch

from sglang.srt.platforms import current_platform

from .protocol import recv_msg, send_msg
from .transport import VMM_FD_BACKEND, VmmFdTransportBackend, recv_fds, send_fds
from .vmm_layout import LAYOUT_VERSION, check_layout_device, check_layout_version

logger = logging.getLogger(__name__)

PEER_PROTOCOL_VERSION = 1

PEER_IDENTITY_REQUEST = "peer_identity"
PEER_FETCH_SHARD_REQUEST = "peer_fetch_shard"

# The fields two daemons must agree on to be holding the same weights. The
# layout fields (tp_size, ranks) are deliberately absent: crossing layouts is
# the point of a peer fetch, so a fingerprint that included them would reject
# every transfer worth making.
_FINGERPRINT_FIELDS = (
    "checkpoint_id",  # the requested model path and revision
    "model_arch",
    "dtype",
    "quant_method",
    "quant_config_hash",
)


class PeerTransferError(RuntimeError):
    """A peer fetch failed. Carries no device state; safe to retry."""


class PeerProtocolVersionError(PeerTransferError):
    """The two daemons do not speak the same peer protocol."""


class PeerShardUnavailableError(PeerTransferError):
    """The peer does not hold the requested tensor."""


class PeerShardMismatchError(PeerTransferError):
    """The peer holds the tensor but not in the shape the caller asked for."""


def checkpoint_fingerprint(config: Mapping[str, Any]) -> str:
    """Identify the weights a daemon holds, independent of how they are split.

    ``config`` is the daemon's LoadSpec as a dict. Two daemons with the same
    fingerprint are holding the same numbers, so one may serve the other
    whatever its own TP/EP layout is.
    """
    missing = [field for field in _FINGERPRINT_FIELDS if field not in config]
    if missing:
        raise ValueError(f"load spec is missing {missing}")
    content = {field: config[field] for field in _FINGERPRINT_FIELDS}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _host_id() -> str:
    """Identify this machine, so a peer address can be judged same-host.

    A dma-buf is only meaningful on the host that exported it, and
    ``/etc/machine-id`` survives a hostname change, so it is preferred.
    """
    try:
        with open("/etc/machine-id", encoding="ascii") as handle:
            if machine_id := handle.read().strip():
                return machine_id
    except OSError:
        pass
    return socket.gethostname()


class PeerIdentity(msgspec.Struct, frozen=True):
    """Who a daemon is, and which weights in which layout it holds.

    ``daemon_id`` is per process, so a restarted daemon on the same device is
    not mistaken for the previous one and stale registrations are detectable.
    """

    daemon_id: str
    host_id: str
    device_uuid: str
    device_type: str
    checkpoint_fingerprint: str
    layout_version: int
    transport_backend: str
    tp_size: int
    tp_rank: int
    pp_size: int
    pp_rank: int
    ep_size: int
    moe_ep_rank: int
    pid: int

    @classmethod
    def for_daemon(
        cls,
        *,
        config: Mapping[str, Any],
        device_uuid: str,
        transport_backend: str,
        daemon_id: Optional[str] = None,
    ) -> PeerIdentity:
        return cls(
            daemon_id=daemon_id or uuid.uuid4().hex,
            host_id=_host_id(),
            device_uuid=device_uuid,
            device_type=current_platform.device_type,
            checkpoint_fingerprint=checkpoint_fingerprint(config),
            layout_version=LAYOUT_VERSION,
            transport_backend=transport_backend,
            tp_size=config["tp_size"],
            tp_rank=config["tp_rank"],
            pp_size=config["pp_size"],
            pp_rank=config["pp_rank"],
            ep_size=config["ep_size"],
            moe_ep_rank=config["moe_ep_rank"],
            pid=os.getpid(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return msgspec.structs.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PeerIdentity:
        fields = {field: data.get(field) for field in cls.__struct_fields__}
        try:
            return cls(**fields)
        except TypeError as error:
            raise PeerTransferError(f"malformed peer identity: {error}") from error

    def same_host(self, other: PeerIdentity) -> bool:
        return self.host_id == other.host_id

    def describe(self) -> str:
        return (
            f"daemon {self.daemon_id[:8]} on {self.device_type} "
            f"{self.device_uuid} (tp {self.tp_rank}/{self.tp_size}, pid {self.pid})"
        )


def check_peer_protocol_version(version: Any) -> None:
    if version != PEER_PROTOCOL_VERSION:
        raise PeerProtocolVersionError(
            f"peer protocol version {version!r} is not the {PEER_PROTOCOL_VERSION} "
            f"this daemon speaks; run both daemons from the same build"
        )


def _entry_summary(entry: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "dtype": entry["dtype"],
        "shape": list(entry["shape"]),
        "stride": list(entry["stride"]),
        "storage_nbytes": entry["storage_nbytes"],
    }


# ----------------------------------------------------------------------
# Source daemon
# ----------------------------------------------------------------------


def serve_peer_identity(conn: socket.socket, identity: PeerIdentity) -> None:
    """Answer ``peer_identity``."""
    send_msg(
        conn,
        {
            "status": "ok",
            "peer_protocol_version": PEER_PROTOCOL_VERSION,
            "identity": identity.to_dict(),
        },
    )


def serve_peer_shard(
    conn: socket.socket,
    request: Mapping[str, Any],
    *,
    identity: PeerIdentity,
    entries: Mapping[str, Mapping[str, Any]],
    backend: Any,
) -> None:
    """Answer ``peer_fetch_shard``: one layout entry and one allocation fd.

    Every refusal is reported before the fd is exported, so a rejected request
    costs the peer nothing and leaks no descriptor.
    """
    try:
        check_peer_protocol_version(request.get("peer_protocol_version"))
    except PeerProtocolVersionError as error:
        send_msg(conn, {"status": "protocol_mismatch", "message": str(error)})
        return

    if backend.name != VMM_FD_BACKEND:
        send_msg(
            conn,
            {
                "status": "unsupported_transport",
                "message": (
                    f"this daemon serves {backend.name}, which cannot export an "
                    f"allocation as a file descriptor; run it with "
                    f"--weight-cache-transport vmm_fd to serve peers"
                ),
            },
        )
        return

    name = request.get("tensor")
    if not isinstance(name, str) or not name:
        send_msg(conn, {"status": "error", "message": "request names no tensor"})
        return

    entry = entries.get(name)
    if entry is None:
        send_msg(
            conn,
            {
                "status": "unavailable",
                "message": f"this daemon does not hold {name!r}",
                "held": len(entries),
            },
        )
        return

    expect = request.get("expect") or {}
    if expect:
        actual = _entry_summary(entry)
        wrong = {
            key: (value, actual.get(key))
            for key, value in expect.items()
            if key in actual and list_or(value) != list_or(actual.get(key))
        }
        if wrong:
            send_msg(
                conn,
                {
                    "status": "mismatch",
                    "message": f"{name!r} does not match what the peer expected",
                    "expected_vs_actual": wrong,
                },
            )
            return

    fingerprint = request.get("checkpoint_fingerprint")
    if fingerprint is not None and fingerprint != identity.checkpoint_fingerprint:
        send_msg(
            conn,
            {
                "status": "mismatch",
                "message": (
                    "the peer is holding a different checkpoint; refusing to "
                    "serve weights that are not the ones it asked for"
                ),
                "checkpoint_fingerprint": identity.checkpoint_fingerprint,
            },
        )
        return

    try:
        fd, allocation_size, offset_in_allocation = backend.export_entry(entry)
    except (ValueError, NotImplementedError) as error:
        send_msg(conn, {"status": "error", "message": str(error)})
        return

    try:
        send_msg(
            conn,
            {
                "status": "ok",
                "peer_protocol_version": PEER_PROTOCOL_VERSION,
                "layout_version": LAYOUT_VERSION,
                "device_type": identity.device_type,
                "identity": identity.to_dict(),
                "tensor": name,
                "entry": dict(entry),
                "allocation_size": allocation_size,
                "offset_in_allocation": offset_in_allocation,
            },
        )
        send_fds(conn, [fd])
        logger.info(
            "[weight_cache] peer: served %r (%d bytes of a %d-byte allocation) "
            "to a peer daemon",
            name,
            entry["storage_nbytes"],
            allocation_size,
        )
    finally:
        # The descriptor was duplicated into the socket; this process is done
        # with its copy whether or not the send succeeded.
        os.close(fd)


def list_or(value: Any) -> Any:
    """Compare shapes and strides by value, whatever sequence type they arrive as."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return value


# ----------------------------------------------------------------------
# Destination daemon
# ----------------------------------------------------------------------


def fetch_peer_identity(sock: socket.socket) -> PeerIdentity:
    """Ask a peer who it is."""
    send_msg(
        sock,
        {
            "type": PEER_IDENTITY_REQUEST,
            "peer_protocol_version": PEER_PROTOCOL_VERSION,
        },
    )
    response = recv_msg(sock)
    if response.get("status") != "ok":
        raise PeerTransferError(
            f"peer refused an identity request: {response.get('message')}"
        )
    return PeerIdentity.from_dict(response["identity"])


@contextlib.contextmanager
def peer_tensor(
    sock: socket.socket,
    name: str,
    *,
    expect: Optional[Mapping[str, Any]] = None,
    checkpoint_fingerprint_: Optional[str] = None,
) -> Iterator[torch.Tensor]:
    """Map a peer daemon's tensor and yield it as a local tensor.

    The yielded tensor is the peer's memory, mapped into this process on this
    process's device -- not a copy. Copy out of it inside the ``with`` block;
    once the block exits the mapping is gone and the tensor must not be touched.

    Raises ``PeerShardUnavailableError`` if the peer does not hold ``name``, and
    ``PeerShardMismatchError`` if it holds something else under that name.
    """
    send_msg(
        sock,
        {
            "type": PEER_FETCH_SHARD_REQUEST,
            "peer_protocol_version": PEER_PROTOCOL_VERSION,
            "tensor": name,
            "expect": dict(expect) if expect else None,
            "checkpoint_fingerprint": checkpoint_fingerprint_,
        },
    )
    response = recv_msg(sock)
    status = response.get("status")
    if status == "unavailable":
        raise PeerShardUnavailableError(response.get("message", "no such tensor"))
    if status == "mismatch":
        raise PeerShardMismatchError(
            f"{response.get('message')}: {response.get('expected_vs_actual')}"
        )
    if status != "ok":
        raise PeerTransferError(
            f"peer refused to serve {name!r}: {status}: {response.get('message')}"
        )

    # Reject a layout this process cannot map before taking the descriptor, so
    # that a refusal costs no fd. Closing the socket drops what is queued on it.
    # These two guards are the engine path's, where a bad layout is a ValueError;
    # re-raised here so that one peer fetch raises one family of errors.
    try:
        check_layout_version(response.get("layout_version"))
        check_layout_device(response.get("device_type"), current_platform.device_type)
    except ValueError as error:
        raise PeerShardMismatchError(str(error)) from error

    entry = response["entry"]
    allocation_size = response["allocation_size"]
    offset_in_allocation = response["offset_in_allocation"]
    _validate_peer_entry(
        name,
        entry,
        allocation_size=allocation_size,
        offset_in_allocation=offset_in_allocation,
    )

    fds = recv_fds(sock, 1)
    backend = None
    try:
        backend = VmmFdTransportBackend.for_peer_import(fds[0], allocation_size)
        # One allocation was imported, so it is index 0 here whatever index it
        # had in the peer's own layout, and the storage sits where the peer said
        # it does within that allocation.
        local_entry = dict(entry)
        local_entry["alloc_index"] = 0
        local_entry["offset"] = offset_in_allocation
        yield backend.import_tensor(local_entry)
    finally:
        for fd in fds:
            os.close(fd)
        if backend is not None:
            backend.close()


def _validate_peer_entry(
    name: str,
    entry: Mapping[str, Any],
    *,
    allocation_size: Any,
    offset_in_allocation: Any,
) -> None:
    """Refuse a response whose numbers do not describe a mappable tensor.

    This runs before any descriptor is taken, because the alternative to
    checking is mapping a bad range and reading whatever is there.
    """
    for field in ("dtype", "shape", "stride", "storage_offset", "storage_nbytes"):
        if field not in entry:
            raise PeerShardMismatchError(f"{name!r}: peer entry is missing {field!r}")
    for field, value in (
        ("allocation_size", allocation_size),
        ("offset_in_allocation", offset_in_allocation),
        ("storage_nbytes", entry["storage_nbytes"]),
    ):
        if type(value) is not int or value < 0:
            raise PeerShardMismatchError(
                f"{name!r}: {field} is {value!r}, which is not a byte count"
            )
    if allocation_size <= 0:
        raise PeerShardMismatchError(f"{name!r}: allocation size is {allocation_size}")
    end = offset_in_allocation + entry["storage_nbytes"]
    if end > allocation_size:
        raise PeerShardMismatchError(
            f"{name!r}: the storage the peer describes ends at {end}, past the "
            f"{allocation_size}-byte allocation it is supposed to be inside"
        )


def copy_peer_tensor(
    sock: socket.socket,
    name: str,
    *,
    device: torch.device,
    expect: Optional[Mapping[str, Any]] = None,
    checkpoint_fingerprint_: Optional[str] = None,
) -> torch.Tensor:
    """Fetch ``name`` from a peer into memory this process owns.

    The returned tensor outlives the peer mapping, which is what a destination
    daemon needs: it must still hold the weights after the source exits.
    """
    with peer_tensor(
        sock,
        name,
        expect=expect,
        checkpoint_fingerprint_=checkpoint_fingerprint_,
    ) as mapped:
        owned = torch.empty_like(mapped, device=device)
        owned.copy_(mapped)
        # The copy is asynchronous on an accelerator, and the mapping goes away
        # when this block exits, so it has to be finished before then.
        current_platform.synchronize()
        return owned
