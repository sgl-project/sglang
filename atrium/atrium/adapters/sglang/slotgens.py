# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ATRIUM_SGL_READ_AT_PICK on a decode rank (the service's read_at_pick): host-slot generations as their writer keeps
them (atrium/mover/slotgens.py).

``SlotGenWriter`` holds the rank's own arena's table (declared in its hello's arena "gens") and a staging row for the
generations it writes into another process's arena (a host daemon's), both registered with its NIC agents. A move's
ORDERS entry carries its destination slots' new generations ("dst_gens"); ``demotions.demote`` makes them visible
before any byte of the move's data can land:

- its own arena (copy engine or page gather): ``own_store``, CPU stores completed by ``dsb sy`` / ``mfence``
  (``atrium_gens_store``), then the copy is submitted on the same thread;
- another process's arena: ``remote``'s rows, one NIXL WRITE that ``demotions._nic_pump`` polls to DONE before it
  posts the job's first data WRITE.
"""

import numpy as np

from atrium.mover.slotgens import GEN_BYTES, GenTable

from .loads import ARENA_SHIFT

__all__ = ["GenRows", "SlotGenWriter"]

_MASK = (1 << ARENA_SHIFT) - 1


class GenRows:
    """A move's generation WRITE into another process's table: the values in staging order, and its rows."""

    __slots__ = ("values", "la", "ra", "nb")

    def __init__(self, values, la, ra, nb):
        self.values, self.la, self.ra, self.nb = values, la, ra, nb


class SlotGenWriter:
    """A decode rank's generation memory, registered with ``agents`` (the arena's readers' and its writer's)."""

    def __init__(self, arena, max_slots: int, agents):
        self.own = None
        if arena is not None:
            gs = arena.get("group_slots")
            self.own = GenTable({0: arena["slots"]} if gs is None else gs)
        self.stage = np.zeros(max(1, int(max_slots)), np.uint64)
        self.rows = [(int(self.stage.ctypes.data), int(self.stage.nbytes))]
        if self.own is not None:
            self.rows.append((self.own.address, int(self.own.memory.nbytes)))
        self.registered = []
        for nic in agents:
            nic.register(self.rows, "DRAM")
            self.registered.append((nic, list(self.rows)))

    def layout(self):
        """The own arena's table for the hello ([[lg, address], ...]); None without an arena."""
        return None if self.own is None else [list(x) for x in self.own.layout]

    def own_store(self, lg: int, gslots, gens) -> None:
        self.own.store(lg, np.asarray(gslots, np.int64) & _MASK, gens)

    def remote(self, layout, lg: int, gslots, gens) -> GenRows:
        """The WRITE of ``gens`` into the table ``layout`` (the destination arena's READY "gens") at ``gslots``: one row
        per run of consecutive slots, from the staging row (filled when it is posted: jobs post one after another)."""
        if not layout:
            raise KeyError("the destination arena has no generation table")
        slot = np.asarray(gslots, np.int64) & _MASK
        if slot.size > self.stage.size or slot.size != len(gens):
            raise ValueError(f"{slot.size} slots, {len(gens)} generations, a staging row of {self.stage.size}")
        order = np.argsort(slot, kind="stable")
        s = slot[order]
        cut = np.flatnonzero(np.diff(s) != 1) + 1
        first = np.concatenate(([0], cut)).astype(np.int64)
        n = np.diff(np.concatenate((first, [s.size]))).astype(np.int64)
        table = {int(g): int(a) for g, a in layout}[int(lg)]
        return GenRows(np.asarray(gens, np.uint64)[order], self.stage.ctypes.data + GEN_BYTES * first,
                       table + GEN_BYTES * s[first], GEN_BYTES * n)

    def fill(self, rows: GenRows) -> None:
        self.stage[: rows.values.size] = rows.values

    def close(self) -> None:
        while self.registered:
            nic, rows = self.registered[0]
            nic.deregister(rows, "DRAM")
            self.registered.pop(0)
