"""Lender registry: lenders publish JSON files, prefill ranks claim slots."""

from __future__ import annotations

import glob
import os
import socket
import tempfile

import msgspec


class LenderInfo(msgspec.Struct):
    host: str
    ip: str
    socket: int
    base: int
    size: int
    # Bytes at the start of the lender's memory that ranks never write;
    # the first len(token) bytes hold the token a rank reads back,
    # to confirm that a failed lender is the same process again.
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


def _claim_path(registry: str, slot: int) -> str:
    return os.path.join(registry, f"claim-{slot:04d}")


def _write_owner_file(path: str, ident: str) -> str:
    fd, tmp = tempfile.mkstemp(
        dir=os.path.dirname(path), prefix=f"{os.path.basename(path)}.tmp."
    )
    with os.fdopen(fd, "w") as f:
        f.write(ident)
        f.flush()
        os.fsync(f.fileno())
    return tmp


def _create_claim(path: str, ident: str) -> bool:
    # A claim is published with its owner already written,
    # so a rank that dies while claiming never leaves an ownerless claim.
    tmp = _write_owner_file(path=path, ident=ident)
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        os.unlink(tmp)
    return True


def _read_claim(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _dead_local_holder_pid(ident: str) -> int:
    # A claim reads "<host> pid=<pid> ..." (VictimL3Storage._rank_ident).
    words = ident.split()
    if len(words) < 2 or words[0] != socket.gethostname():
        return 0
    pid = words[1].removeprefix("pid=")
    if not words[1].startswith("pid=") or not pid.isdigit() or int(pid) <= 0:
        return 0
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return int(pid)
    except PermissionError:
        return 0
    return 0


def _stale_holder(path: str) -> str:
    # The takeover marker's key for a claim no live process holds, else "".
    try:
        with open(path) as f:
            holder = f.read()
            inode = os.fstat(f.fileno()).st_ino
    except OSError:
        return ""
    if not holder:
        # An empty claim (a rank of an earlier version died mid-claim) names no holder;
        # its inode keys the marker, so each empty file is taken over once.
        return f"empty-{inode}"
    dead = _dead_local_holder_pid(holder)
    return str(dead) if dead else ""


def _take_over_claim(path: str, ident: str) -> bool:
    stale = _stale_holder(path)
    # The exclusive marker lets only one restarted rank take over each exited holder.
    if not stale or not _create_claim(path=f"{path}.takeover-{stale}", ident=ident):
        return False
    os.replace(_write_owner_file(path=path, ident=ident), path)
    return True


def claim_slot(registry: str, sharers: int, ident: str) -> int:
    """Claim the lowest free slot by linking in a claim file that names its owner;
    with none free, take over an empty claim
    or one held by an exited process on this host.
    Every rank that shares the lenders holds one slot,
    counting prefill workers x PP stages x TP ranks,
    and slot i owns the i-th 1/sharers of each lender."""
    for slot in range(sharers):
        if _create_claim(path=_claim_path(registry=registry, slot=slot), ident=ident):
            return slot
    for slot in range(sharers):
        if _take_over_claim(
            path=_claim_path(registry=registry, slot=slot), ident=ident
        ):
            return slot
    raise RuntimeError(f"all {sharers} slots in {registry} are claimed")


def release_slot(registry: str, slot: int, ident: str) -> None:
    """Drop this rank's claim,
    so a restarted server on the same registry can take the slot;
    a claim now held by another rank is left alone."""
    path = _claim_path(registry=registry, slot=slot)
    if _read_claim(path) == ident:
        os.unlink(path)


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
