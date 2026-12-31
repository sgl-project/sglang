# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chain tier reads from a local host daemon's sealed memfd through the CUDA copy engine, posted with the NIC reads.

Only the tier pull worker calls this object. Mapping, registration and copies never run on the scheduler.
The host daemon's existing shared-memory protocol supplies a read-only mapping of the same slots the directory
selected. Remote or not-yet-mapped arenas retain the ordinary NIC path. A retired mapping is released only between
completed copies; an uncertain CUDA failure keeps it and the fixed landing window alive.

ATRIUM_SGL_P_TIER_HOST_MAP, read once at construction: ``all`` maps every local arena; ``off`` maps none (every host
read takes the NIC path); ``socket`` maps an arena only when its first page sits on this GPU's NUMA node
(``arena_numa``, as a decode rank's own arena), found before it is registered; another arena, or one whose page
node is unknown, takes the NIC path.
"""

import dataclasses
import os

import numpy as np

from atrium.platform import sharedmem

from .arenamem import page_numa
from .loads import ARENA_SHIFT, group_positions
from .settings import PrefillSettings


@dataclasses.dataclass
class HostMapping:
    key: tuple
    conn: object
    base: int
    size: int
    refs: int = 0
    retiring: bool = False


class HostCopies:
    def __init__(self, tier, io=None):
        self.tier, self.io = tier, io
        self.maps, self.pending, self.refused = {}, {}, set()
        self.ready, self.waiting = None, {}  # (the last READY's arenas taken; idx -> one its daemon has not answered)
        self.uncertain = False
        self.copier = self.stream = None
        self.held = []
        how = PrefillSettings.read("tier_host_map")
        self.numa = None  # (socket: the NUMA node whose arenas it maps)
        self.off = how == "off"
        if self.off:
            self.copy = self._nic_only
        elif how == "socket":
            from .nicagent import arena_numa

            self.numa = arena_numa(tier.mover.rail)

    @staticmethod
    def _nic_only(reads):
        return reads, 0, None

    def _io(self):
        if self.io is None:
            self.io = HostRegistration(self.tier.device)
        return self.io

    def _map(self, idx, arena):
        sh = arena.get("shared") or {}
        if not sh or not (sh["local"] if "local" in sh else int(arena.get("node", -1)) == self.tier.rank.node):
            return None
        key = (idx, sh.get("boot"))
        old = self.maps.get(idx)
        if old is not None:
            if old.key == key and not sharedmem.closed(old.conn):
                return old
            del self.maps[idx]
            self._retire(old)
        if key in self.refused:
            return None
        item = self.pending.get(idx)
        if item is not None and item[0] != key:
            item[1].close()
            self.pending.pop(idx)
            item = None
        conn, base, size = None, 0, int(arena["size"])
        try:
            if item is None:
                self.pending[idx] = (key, sharedmem.connect(sh["socket"]))
                return None
            conn = item[1]
            got = sharedmem.receive(conn)
            if got is None:
                return None
            fd, header = got
            try:
                if header.get("boot") != sh.get("boot") or int(header.get("size", 0)) < size:
                    raise ValueError("host daemon mapping does not match READY")
                base = sharedmem.map_readonly(fd, size)
            finally:
                os.close(fd)
            if self.numa is not None and (node := page_numa(base)) != self.numa:  # (another socket's, or -1: unknown)
                sharedmem.unmap(base, size)
                base = 0
                conn.close()
                self.pending.pop(idx)
                self.refused.add(key)
                self.tier.wstats["tier_host_map_other_socket" if node >= 0 else "tier_host_map_numa_unknown"] += 1
                return None
            self._io().register(base, size)
        except Exception:  # unavailable local mapping keeps the already-supported NIC source
            if base:
                sharedmem.unmap(base, size)
            if conn is not None:
                conn.close()
            self.pending.pop(idx, None)
            self.refused.add(key)
            self.tier.wstats["tier_host_map_missed"] += 1
            return None
        self.pending.pop(idx)
        mapping = self.maps[idx] = HostMapping(key, conn, base, size)
        self.tier.wstats["tier_host_mapped_bytes"] += size
        return mapping

    def premap(self):
        """Pull worker, every turn: a new READY's local arenas mapped and registered now, before a read needs one (one
        registration holds this process's CUDA driver lock for seconds); an unanswered one is tried again next turn."""
        arenas = getattr(self.tier.mover, "ready_arenas", ())
        if arenas is not self.ready and not self.off:
            self.ready = arenas
            self.waiting.update((int(a["idx"]), a) for a in arenas)
        for idx, a in list(self.waiting.items()):
            if self._map(idx, a) is not None or idx not in self.pending:
                del self.waiting[idx]

    def _retire(self, mapping):
        mapping.retiring = True
        if not mapping.refs:
            self._io().unregister(mapping.base)
            sharedmem.unmap(mapping.base, mapping.size)
            mapping.conn.close()

    def _release(self, mappings):
        for mapping in mappings:
            mapping.refs -= 1
            if mapping.retiring and not mapping.refs:
                self._retire(mapping)

    def copy(self, reads):
        """Return (remaining NIC reads, copied bytes, the local copies in flight: a LocalCopy, or None when nothing
        is), once the local copies are enqueued; the caller posts the NIC reads meanwhile."""
        if self.uncertain:
            raise RuntimeError("a previous local host copy has not proved quiet")
        held = []
        try:
            rest, nbytes, event = self._collect_and_copy(reads, held)
        except BaseException:
            if self.uncertain:
                self.held.extend(held)
            else:
                self._release(held)
            raise
        if event is None:
            self._release(held)
            return rest, nbytes, None
        return rest, nbytes, LocalCopy(self, event, held)

    def _collect_and_copy(self, reads, held):
        mover, rows, rest = self.tier.mover, [], []
        for tag, src, dst, *keys in reads:
            if src.kind != "host":
                rest.append((tag, src, dst, *keys))
                continue
            slots = np.asarray(src.src_pages, np.int64)
            arena_ids = slots >> ARENA_SHIFT
            for idx in np.unique(arena_ids).tolist():
                take = arena_ids == idx
                arena = getattr(mover, "_arena_desc", {}).get(idx, {})
                mapping = self._map(idx, arena)
                pages = np.asarray(dst, np.int64)[take]
                part = dataclasses.replace(src, a=0, b=int(take.sum()), src_pages=slots[take])
                if mapping is None:
                    rest.append((tag, part, pages, *keys))
                    continue
                # Addresses may outlive this record: another record can observe a disconnect before the batch
                # posts its copy. Retire the mapping immediately for new reads, but retain every collected row.
                mapping.refs += 1
                held.append(mapping)
                peer = mover.peers[arena["owner"]]
                regions = {k: (int(v[0]) - int(arena["base"]) + mapping.base, *v[1:])
                           for k, v in peer["host"].items()}
                want = keys[0] if keys else None
                pos = group_positions(slots[take], regions, want, peer["host_mirror"])
                rows.extend(mover.rows(regions, pos, pages, keys=want).values())
        nbytes, event = 0, None
        if rows:
            da, sa, nb = (np.concatenate(x) for x in zip(*rows))
            try:
                event = (self.tier._copy or self._copy)(da, sa, nb)
            except Exception:
                self.uncertain = True
                raise
            nbytes = int(nb.sum())
            self.tier.wstats["tier_host_c2c_bytes"] += nbytes
        return rest, nbytes, event

    def _copy(self, da, sa, nb):
        """A dedicated background stream: tier copies cannot queue ahead of a local hit's device copy. Returns the
        event its copies end at, without waiting for it."""
        import torch
        from atrium.mover.copier import Copier
        from atrium.mover.streams import make_stream

        if self.copier is None:
            self.copier, self.stream = Copier(), make_stream(self.tier.device, torch_mod=torch)
        with torch.cuda.device(self.tier.device):
            self.copier.copy_ranges(da, sa, nb, self.stream.cuda_stream)
            event = torch.cuda.Event()
            event.record(self.stream)
        return event

    def close(self):
        if not self.quiet():
            return
        for mapping in self.maps.values():
            self._retire(mapping)
        for _, conn in self.pending.values():
            conn.close()
        self.maps.clear()
        self.pending.clear()

    def quiet(self):
        """Worker-side completion proof after a failed CUDA call; no scheduler polling or waiting."""
        if self.uncertain and self.stream is not None:
            try:
                if self.stream.query():
                    self.uncertain = False
                    self._release(self.held)
                    self.held.clear()
            except Exception:
                pass  # unknown device state is not a completion proof
        return not self.uncertain


class LocalCopy:
    """One job's local copies in flight on the background stream, and the mappings they read (released once they
    ended). Pull worker only: ``ended`` answers without waiting; a failed query leaves the copies to ``quiet``, which
    then needs the whole stream quiet (``HostCopies.quiet``)."""

    def __init__(self, host, event, held):
        self.host, self.event, self.held, self.failed = host, event, held, False

    def ended(self):
        if self.held is None:
            return not self.failed
        try:
            if not self.event.query():
                return False
        except Exception:
            self.failed, self.host.uncertain = True, True
            self.host.held.extend(self.held)
            self.held = None
            raise
        self.host._release(self.held)
        self.held = None
        return True

    def quiet(self):
        try:
            return self.ended() or self.failed and self.host.quiet()
        except Exception:  # (unknown device state: the stream's own query decides)
            return self.host.quiet()


class HostRegistration:
    """The existing hostd mapping contract: portable, mapped and read-only CUDA registration."""
    def __init__(self, device):
        from cuda.bindings import runtime as rt

        self.rt = rt
        self.flags = rt.cudaHostRegisterPortable | rt.cudaHostRegisterMapped
        attr = getattr(rt.cudaDeviceAttr, "cudaDevAttrHostRegisterReadOnlySupported", None)
        ro = getattr(rt, "cudaHostRegisterReadOnly", None)
        if attr is not None and ro is not None:
            err, supported = rt.cudaDeviceGetAttribute(attr, int(device))
            if err == rt.cudaError_t.cudaSuccess and supported:
                self.flags |= ro

    def register(self, base, size):
        (err,) = self.rt.cudaHostRegister(int(base), int(size), self.flags)
        if err != self.rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"host registration failed: {err}")

    def unregister(self, base):
        (err,) = self.rt.cudaHostUnregister(int(base))
        if err != self.rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"host unregistration failed: {err}")
