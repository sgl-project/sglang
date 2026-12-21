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


def _start_ticks(pid: int) -> int:
    # Clock ticks from boot to the start of pid (/proc/<pid>/stat field 22), or 0;
    # unlike a wall-clock start time, it does not move when the clock is stepped.
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            stat = f.read()
    except OSError:
        return 0
    # Field 2, the command name, may hold spaces; count fields after its ")".
    return int(stat[stat.rindex(b")") + 2 :].split()[19])


def holder_ident(pid: int) -> str:
    """The start of a claim: "<host> pid=<pid> start=<ticks>".
    With the start, a takeover tells an exited holder
    from a live process that reuses its PID."""
    return f"{socket.gethostname()} pid={pid} start={_start_ticks(pid)}"


def _exited_holder_key(ident: str) -> str:
    # The marker key of a claim whose holder on this host has exited, else "".
    words = ident.split()
    if not words or words[0] != socket.gethostname():
        return ""
    fields = dict(word.split("=", 1) for word in words[1:] if "=" in word)
    pid, start = fields.get("pid", ""), fields.get("start", "")
    if not pid.isdigit() or int(pid) <= 0:
        return ""
    if not start.isdigit():
        start = ""  # a claim of an earlier version, keyed by its PID alone
    key = f"{pid}-{start}" if start else pid
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return key
    except PermissionError:
        pass  # a live process of another user
    # A live process that started at other ticks reuses the PID of an exited holder;
    # 0 ticks means unknown.
    now = _start_ticks(int(pid))
    return key if start and int(start) and now and now != int(start) else ""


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
    return _exited_holder_key(holder)


def _take_over_claim(path: str, ident: str) -> bool:
    stale = _stale_holder(path)
    # The exclusive marker, keyed by the holder's PID and start,
    # lets only one restarted rank take over each exited holder.
    if not stale or not _create_claim(path=f"{path}.takeover-{stale}", ident=ident):
        return False
    os.replace(_write_owner_file(path=path, ident=ident), path)
    return True


def claim_slot(registry: str, sharers: int, ident: str) -> int:
    """Claim the lowest free slot by linking in a claim file that names its owner;
    with none free, take over an empty claim
    or one whose holder process on this host has exited,
    including one whose PID a newer process now has.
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
