# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-slot generations (the core switch ``read_at_pick``): the post-read counter of host arenas.

Each slot of a host arena's layer group has one 8-byte word in its arena's generation table, registered with the NIC
agents the arena's bytes are read through. The service gives a slot a new value whenever it allocates the slot to a
move (one service-wide counter: no value is given twice) and sends the values with the move (ORDERS "dst_gens"). The
writer makes them visible before any byte of the move's data can land:

- into its own arena (the copy engine, or the page gather's CPU scatter): ``GenTable.store``, relaxed CPU stores then
  the architecture's barrier (``atrium_gens_store``: ``dsb sy`` on aarch64, ``mfence`` on x86-64), on the thread that
  then submits the copy;
- into another process's arena: a NIXL WRITE of the values polled to completion before its first data WRITE is posted.

A reader reads the words after its data reads completed (the native post-read check) and compares them with the values
its grant carried (a load's "gens"): a slot written again since holds another value. A slot dropped but not written
again keeps its value and its bytes, and is accepted.

A host daemon's table is the end of its arena (the service carves it there, ``table_bytes``); a rank's own arena's is
an allocation of its own (``GenTable``), declared in its hello's arena "gens". Either way the arena's READY entry says
where: "gens" [[lg, address], ...], slot s of group lg at address + 8 s. A fresh table is zero, a value the service
never gives.
"""

import numpy as np

from .epoch import build_lib

__all__ = ["GEN_BYTES", "GenTable", "layout", "table_bytes"]

GEN_BYTES = 8
#: a table's bytes are rounded up to whole 4 KiB pages; a reader's descriptor never crosses one (registration pieces
#: start on page boundaries)
PAGE = 4096


def table_bytes(num_slots) -> int:
    """Bytes of an arena's generation table for ``num_slots`` {lg: slots}, whole pages."""
    n = sum(int(v) for v in num_slots.values()) * GEN_BYTES
    return -(-n // PAGE) * PAGE


def layout(num_slots, address: int) -> list:
    """[[lg, address], ...]: the groups' tables one after another from ``address``, ascending lg."""
    out, at = [], int(address)
    for lg, n in sorted((int(k), int(v)) for k, v in num_slots.items()):
        out.append([lg, at])
        at += n * GEN_BYTES
    return out


class GenTable:
    """A rank's own arena's generation table: one zeroed allocation, its groups' tables in ``layout`` order."""

    def __init__(self, num_slots):
        self.num_slots = {int(k): int(v) for k, v in num_slots.items()}
        self.memory = np.zeros(max(1, table_bytes(self.num_slots) // GEN_BYTES), np.uint64)
        self.address = int(self.memory.ctypes.data)
        self.layout = layout(self.num_slots, self.address)
        self.tables = dict((lg, at) for lg, at in self.layout)
        self._lib = build_lib()

    def store(self, lg: int, slots, values) -> None:
        """Group ``lg``'s words of ``slots`` (arena slot ids) set to ``values``, the stores completed when it returns."""
        s = np.ascontiguousarray(slots, np.int64)
        v = np.ascontiguousarray(values, np.uint64)
        if s.size != v.size or (s.size and (s.min() < 0 or s.max() >= self.num_slots[int(lg)])):
            raise ValueError(f"generations of {s.size} slots with {v.size} values outside group {lg}'s table")
        self._lib.atrium_gens_store(self.tables[int(lg)], s.ctypes.data, v.ctypes.data, s.size)

    def values(self, lg: int, slots) -> np.ndarray:
        """Group ``lg``'s words of ``slots`` as they are now (tests, diagnostics)."""
        n = self.num_slots[int(lg)]
        at = (self.tables[int(lg)] - self.address) // GEN_BYTES
        return self.memory[at: at + n][np.asarray(slots, np.int64)]
