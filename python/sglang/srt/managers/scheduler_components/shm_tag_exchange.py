"""Shared-memory all-gather of a few small integers among the ranks of one host.

The scheduler loop runs two tiny CPU collectives on every pass (the request
broadcast size and the HiCache ready counts). Over the gloo backend each one
costs a few hundred microseconds even when every rank is ready. When all ranks
of the group share a host, this exchange replaces them with a shared-memory
table.

Every stored element carries the call's sequence tag in its high bits, and
readers check each element on its own. So the protocol needs no ordering
between stores of different elements, only single-copy atomic aligned 64-bit
loads and stores. The table is double-buffered by sequence parity: a rank can
reuse a slot only after every rank has published the next call, which a rank
does only after it has finished reading the previous call.

Enabled by SGLANG_OPT_SCHEDULER_SHM_SYNC=1 (default off). Groups that span hosts
keep the stock gloo path unless SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST=1 is also
set: then each host exchanges through shared memory and only the host leaders
meet in one small gloo all_gather (HierTagExchange).
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import socket
import time
from array import array
from multiprocessing import shared_memory
from typing import Any, Callable, Dict, List, Optional, Sequence
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device

logger = logging.getLogger(__name__)

_TAG_BITS = 23
_VAL_BITS = 40
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1


class ShmTagExchange:
    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        width: int = 8,
        rows: Optional[int] = None,
    ):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = width
        # One row per rank for allgather; publish_rows / read_rows may use any row count.
        self.rows = self.world if rows is None else rows
        self.seq = 0
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        nbytes = 2 * self.rows * width * 8
        ranks = dist.get_process_group_ranks(group)
        self._creator = self.rank == 0
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name(f"edgex{kind}")
            )
            self.shm.buf[:nbytes] = bytes(nbytes)
            dist.broadcast_object_list([self.shm.name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            # The creator owns unlinking; do not let this process's tracker unlink it.
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])
        self.table = (ctypes.c_int64 * (2 * self.rows * width)).from_buffer(
            self.shm.buf
        )
        dist.barrier(group=group)

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        """Every rank passes the same number of values, each in [0, 2**40)."""
        n = len(values)
        assert n <= self.width and self.rows == self.world
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, values, tag)
        return self._wait_rows(base, n, tag)

    def publish_rows(self, table: Sequence[Sequence[int]]) -> None:
        """Single writer: stores every row of this call; the other ranks call read_rows."""
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        for r, row in enumerate(table):
            self._store(base + r * self.width, row, tag)

    def read_rows(self, n: int) -> List[List[int]]:
        self.seq += 1
        tag = self.seq & _TAG_MASK
        return self._wait_rows((self.seq & 1) * self.rows * self.width, n, tag)

    def _store(self, start: int, values: Sequence[int], tag: int) -> None:
        tagged = tag << _VAL_BITS
        for i, v in enumerate(values):
            if not 0 <= v <= _VAL_MASK:
                raise ValueError(f"shm exchange value out of range: {v}")
            self.table[start + i] = tagged | v

    def _wait_rows(self, base: int, n: int, tag: int) -> List[List[int]]:
        t = self.table
        out: List[List[int]] = []
        deadline = None
        for r in range(self.rows):
            row = base + r * self.width
            vals = []
            for i in range(n):
                x = t[row + i]
                while (x >> _VAL_BITS) != tag:
                    if deadline is None:
                        deadline = time.monotonic() + self.timeout_s
                    elif time.monotonic() > deadline:
                        raise RuntimeError(
                            f"shm exchange timed out after {self.timeout_s:.0f}s waiting "
                            f"for rank {r} (seq {self.seq}); a peer scheduler is stuck or dead"
                        )
                    os.sched_yield()
                    x = t[row + i]
                vals.append(x & _VAL_MASK)
            out.append(vals)
        return out

    def close(self):
        try:
            del self.table
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass


class _LeaderLink:
    """Persistent TCP connection between the two host leaders; one send and one exact
    receive per call (payloads are a few hundred bytes, so the sends never block)."""

    def __init__(self, leaders: dist.ProcessGroup, first: bool, timeout_s: float):
        from sglang.srt.utils.network import get_local_ip_auto

        server = None
        box: List[Optional[tuple]] = [None]
        if first:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind(("0.0.0.0", 0))
            server.listen(1)
            box[0] = (get_local_ip_auto(), server.getsockname()[1])
        src = dist.get_process_group_ranks(leaders)[0]
        dist.broadcast_object_list(box, src=src, group=leaders)
        if first:
            server.settimeout(timeout_s)
            self.sock, _ = server.accept()
            server.close()
        else:
            self.sock = socket.create_connection(box[0], timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def swap(self, payload: bytes) -> bytes:
        self.sock.sendall(len(payload).to_bytes(4, "little") + payload)
        size = int.from_bytes(self._recv_exact(4), "little")
        return self._recv_exact(size)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    "Shared-memory exchange leader link closed by the peer leader"
                )
            buf += chunk
        return bytes(buf)


class HierTagExchange:
    """ShmTagExchange.allgather for a group that spans hosts: ranks exchange through
    shared memory on their host, and only the host leaders run one gloo all_gather."""

    def __init__(self, group: dist.ProcessGroup, kind: str, width: int = 8):
        ranks = dist.get_process_group_ranks(group)
        me = dist.get_rank(group)
        hostnames: List[Optional[str]] = [None] * len(ranks)
        dist.all_gather_object(hostnames, socket.gethostname(), group=group)
        hosts = list(dict.fromkeys(hostnames))
        # Group ranks per host, in group-rank order (new_group keeps that order).
        self.members = [
            [i for i, h in enumerate(hostnames) if h == host] for host in hosts
        ]
        # new_group is collective over the default group: every rank creates every subgroup.
        local_groups = [
            dist.new_group([ranks[i] for i in m], backend="gloo") for m in self.members
        ]
        self.leaders = dist.new_group(
            [ranks[m[0]] for m in self.members], backend="gloo"
        )
        host = hosts.index(hostnames[me])
        self.is_leader = me == self.members[host][0]
        self.host = host
        self.world = len(ranks)
        self.width = width
        self.local_max = max(len(m) for m in self.members)
        self.local = ShmTagExchange(local_groups[host], kind + "l", width)
        self.full = ShmTagExchange(
            local_groups[host], kind + "f", width, rows=self.world
        )
        # Two hosts: the leaders swap rows over one TCP connection instead of a gloo all_gather.
        self.link = None
        if (
            self.is_leader
            and len(self.members) == 2
            and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get()
        ):
            self.link = _LeaderLink(self.leaders, host == 0, self.local.timeout_s)

    def allgather(self, values: Sequence[int]) -> List[List[int]]:
        n = len(values)
        rows_here = self.local.allgather(values)
        if not self.is_leader:
            return self.full.read_rows(n)
        mine = [v for row in rows_here for v in row]
        if self.link is not None:
            peer = array("q")
            peer.frombytes(self.link.swap(array("q", mine).tobytes()))
            per_host = (
                [mine, peer.tolist()] if self.host == 0 else [peer.tolist(), mine]
            )
        else:
            flat = torch.zeros(self.local_max * n, dtype=torch.int64)
            flat[: len(mine)] = torch.tensor(mine, dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            dist.all_gather(outs, flat, group=self.leaders)
            per_host = [out.tolist() for out in outs]
        table: List[List[int]] = [[] for _ in range(self.world)]
        for m, vals in zip(self.members, per_host):
            for j, g in enumerate(m):
                table[g] = vals[j * n : (j + 1) * n]
        self.full.publish_rows(table)
        return table


_EXCHANGES: Dict[tuple, object] = {}


def get_shm_exchange(
    group: Optional[dist.ProcessGroup],
    kind: str,
    multihost: bool = False,
    width: int = 8,
):
    """Collective on first call per (group, kind): every rank of the group must call it
    at the same point. Returns None (stock path) when disabled, under --sleep-on-idle,
    or when the group spans hosts and the caller did not opt in with multihost=True."""
    if group is None:
        return None
    key = (id(group), kind)
    if key not in _EXCHANGES:
        if (
            not envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get()
            # an idle rank 0 sleeps in its poller; the waiting ranks would spin meanwhile
            or get_device().sleep_on_idle
            or dist.get_world_size(group) <= 1
        ):
            _EXCHANGES[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            same = in_the_same_node_as(group, source_rank=0)
            if all(same):
                _EXCHANGES[key] = ShmTagExchange(group, kind, width)
                logger.info(
                    "Shared-memory exchange '%s' enabled for a %d-rank group",
                    kind,
                    dist.get_world_size(group),
                )
            elif (
                multihost
                and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get()
                and dist.get_world_size() == dist.get_world_size(group)
            ):
                # Only when this group is the whole default group, so the subgroup
                # creation inside is collective over exactly these ranks.
                _EXCHANGES[key] = HierTagExchange(group, kind, width)
                logger.info(
                    "Hierarchical shared-memory exchange '%s' enabled for a %d-rank group on %d hosts",
                    kind,
                    dist.get_world_size(group),
                    len(_EXCHANGES[key].members),
                )
            else:
                _EXCHANGES[key] = None
    return _EXCHANGES[key]


# Arbitrary: one poll of about 130 prompts of 60K int32 tokens fits a slot;
# a larger payload takes the gloo broadcast.
SHM_PAYLOAD_SLOT_BYTES = 32 << 20

# Machines whose stores and loads stay in program order across cores (TSO).
_TSO_MACHINES = ("x86_64", "AMD64")


class ShmPayloadSlots:
    """Two single-writer payload slots beside one ShmTagExchange.

    Every rank calls next_slot() once per exchange call k; the writer fills slot
    k % 2 before its allgather for call k, and readers read it after theirs.
    The writer reaches call k + 2 only after its allgather for call k + 1
    returned, which needs every reader to have published call k + 1, which a
    reader does only after its read of call k. So a slot is never rewritten
    while a reader is in it. The payload store precedes the tag store and
    readers load the tag first; only TSO machines keep both orders.
    """

    def __init__(self, shm: shared_memory.SharedMemory, slot_bytes: int):
        self.shm = shm
        self.slot_bytes = slot_bytes
        self._calls = 0

    @classmethod
    def open(
        cls, group: dist.ProcessGroup, kind: str, slot_bytes: int
    ) -> Optional[ShmPayloadSlots]:
        """Collective over group; every rank gets slots, or every rank gets None."""
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        creator = dist.get_rank(group) == 0
        shm = None
        name: List[Optional[str]] = [None]
        if creator:
            try:
                need_bytes = 2 * slot_bytes
                has_space = True
                if os.path.isdir("/dev/shm") and hasattr(os, "statvfs"):
                    st = os.statvfs("/dev/shm")
                    if st.f_bavail * st.f_frsize < need_bytes:
                        logger.warning(
                            "Insufficient /dev/shm headroom (%d < %d bytes) for request payload slots; falling back to gloo",
                            st.f_bavail * st.f_frsize,
                            need_bytes,
                        )
                        has_space = False
                if has_space:
                    shm = shared_memory.SharedMemory(
                        create=True, size=need_bytes, name=make_shm_name(f"p{kind}")
                    )
                    # ftruncate alone can succeed on a full tmpfs and SIGBUS on write.
                    if hasattr(os, "posix_fallocate") and getattr(shm, "_fd", -1) >= 0:
                        os.posix_fallocate(shm._fd, 0, need_bytes)
                    name[0] = shm.name
            except OSError:
                if shm is not None:
                    shm.unlink()
                    shm.close()
                    shm = None
                logger.warning(
                    "Cannot allocate the request payload segment; falling back to gloo",
                    exc_info=True,
                )
        dist.broadcast_object_list(
            name, src=dist.get_process_group_ranks(group)[0], group=group
        )
        if not creator and name[0] is not None:
            try:
                # The creator owns unlinking; do not let this process's tracker unlink it.
                with patch(
                    "multiprocessing.resource_tracker.register", lambda *a, **k: None
                ):
                    shm = shared_memory.SharedMemory(name=name[0])
            except OSError:
                logger.warning("Cannot attach the request payload segment", exc_info=True)
        attached = torch.tensor([int(shm is not None)], dtype=torch.int32)
        dist.all_reduce(attached, op=dist.ReduceOp.MIN, group=group)
        if creator and shm is not None:
            # Every rank has mapped it, so the name is no longer needed and a
            # crash cannot leak the segment.
            shm.unlink()
        if not attached.item():
            if shm is not None:
                shm.close()
            return None
        return cls(shm, slot_bytes)

    def next_slot(self) -> int:
        slot = self._calls & 1
        self._calls += 1
        return slot

    def write(self, slot: int, payload: bytes) -> None:
        start = slot * self.slot_bytes
        self.shm.buf[start : start + len(payload)] = payload

    def read(self, slot: int, size: int, loads: Callable[[memoryview], Any]) -> Any:
        """loads must not keep a reference into the view, as pickle.loads does not."""
        start = slot * self.slot_bytes
        with self.shm.buf[start : start + size] as view:
            return loads(view)

    def close(self) -> None:
        self.shm.close()


_PAYLOAD_SLOTS: Dict[tuple, Optional[ShmPayloadSlots]] = {}


def get_shm_payload_slots(exchange, kind: str) -> Optional[ShmPayloadSlots]:
    """Collective on first call per (exchange group, kind), like get_shm_exchange.
    None unless the exchange is a single-host ShmTagExchange on a TSO machine."""
    if not isinstance(exchange, ShmTagExchange):
        return None
    key = (id(exchange.group), kind)
    if key not in _PAYLOAD_SLOTS:
        if platform.machine() in _TSO_MACHINES:
            _PAYLOAD_SLOTS[key] = ShmPayloadSlots.open(
                exchange.group, kind=kind, slot_bytes=SHM_PAYLOAD_SLOT_BYTES
            )
        else:
            _PAYLOAD_SLOTS[key] = None
    return _PAYLOAD_SLOTS[key]


def fold_u64(x: int) -> List[int]:
    """Split an arbitrary int into two 32-bit halves of its low 64 bits."""
    x &= (1 << 64) - 1
    return [x & 0xFFFFFFFF, x >> 32]
