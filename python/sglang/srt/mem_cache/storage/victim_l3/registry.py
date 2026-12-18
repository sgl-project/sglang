"""Lender registry: lenders publish JSON files, prefill ranks claim slots."""

from __future__ import annotations

import glob
import os
import socket

import msgspec


class LenderInfo(msgspec.Struct):
    host: str
    ip: str
    socket: int
    base: int
    size: int
    # Bytes at the start of the lender's memory that ranks never write: the
    # first len(token) bytes hold the token a rank reads back to confirm that
    # a failed lender is the same process again.
    reserved: int = 4096
    token: str = ""
    # RDMA device -> transfer engine session ("ip:port").
    engines: dict[str, str] = {}
    pid: int = 0


def lender_path(registry: str, host: str, socket_id: int) -> str:
    return os.path.join(registry, f"lender-{host}-s{socket_id}.json")


def atomic_write_json(path: str, obj) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(msgspec.json.encode(obj))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def read_lenders(registry: str) -> list[LenderInfo]:
    """Every readable lender file, ordered by (host, socket)."""
    out = []
    for path in sorted(glob.glob(os.path.join(registry, "lender-*.json"))):
        try:
            with open(path, "rb") as f:
                out.append(msgspec.json.decode(f.read(), type=LenderInfo))
        except (OSError, msgspec.DecodeError, msgspec.ValidationError):
            continue
    out.sort(key=lambda d: (d.host, d.socket))
    return out


def claim_slot(registry: str, sharers: int, ident: str) -> int:
    """Claim the lowest free slot with an exclusive file create. Every rank
    that shares the lenders (prefill workers x PP stages x TP ranks) holds
    one slot, and slot i owns the i-th 1/sharers of each lender."""
    for slot in range(sharers):
        path = os.path.join(registry, f"claim-{slot:04d}")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as f:
            f.write(ident)
        return slot
    raise RuntimeError(f"all {sharers} slots in {registry} are claimed")


def route_ip(peer: str) -> str:
    """Local address of the route toward peer (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((peer, 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()
