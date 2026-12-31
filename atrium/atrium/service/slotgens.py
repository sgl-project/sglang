# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host arenas' carving, and their slots' generations under the core switch ``read_at_pick``
(atrium/mover/slotgens.py).

With the switch on, every host slot has a generation: the service gives a slot the next value of one counter each
time it allocates the slot to a move (``_dst_gens``, in the move's ORDERS entry "dst_gens"; O(1) per slot, in the
routing that allocated it), keeps the values it gave, and sends a host block's with every load that reads it ("gens",
``_gens_label``). A host daemon's table is carved off the end of its arena (``_carve``), a device arena's is host
memory of its own (hello arena "gens_mem"); a rank's own arena's is its own, declared in its hello's arena "gens".
READY says where each arena's is (``_gens_meta``).

Off, nothing of it runs: the carve is the plain one, no move or load carries generations and READY no tables.
"""

from typing import Dict, Optional

import numpy as np

from atrium.mover import slotgens as SG
from atrium.service import protocol as P
from atrium.service.facts import Refusal
from atrium.service.instance import Gang

__all__ = ["SlotGens"]


class SlotGens:
    """A mixin of ``AtriumService`` (service.py)."""

    def _gens_init(self) -> None:
        self.slot_gens = False  # the core switch read_at_pick as the build left it (facts.ENGINE_NEEDS)
        #: arena index -> {lg: the generation the service gave each slot last}
        self._gens: Dict[int, Dict[int, np.ndarray]] = {}
        self._gen_next = 1  # (0 is a fresh table's word: never given)

    # ------------------------------------------------------------------------------------------ carving
    def _carve(self, size: int, gens_mem=None) -> tuple:
        """A host daemon's arena of ``size`` bytes in whole-head slots: ``_carve_slots``; with read_at_pick, of what is
        left after its generation table (the arena's last bytes), unless the table has memory of its own (a device
        arena's hello arena "gens_mem")."""
        out = self._carve_slots(size)
        if not self.slot_gens or gens_mem:
            return out
        return self._carve_slots(max(0, int(size) - SG.table_bytes(out[0])))

    def _gens_short(self, p, num_slots=None) -> Optional[str]:
        """Why host daemon ``p``'s own generation table (hello arena "gens_mem": [address, bytes]) cannot hold the words
        of its arena's slots, ``num_slots`` (None: as the built directory carves it); None when it can or has none."""
        gm = (p.arena or {}).get("gens_mem") if p.role == P.HOSTD else None
        if not gm or not self.slot_gens or num_slots is None and self.core is None:
            return None
        ns = self._carve(int(p.arena["size"]), gm)[0] if num_slots is None else num_slots
        need = SG.table_bytes(ns)
        if int(gm[1]) >= need:
            return None
        return (f"read_at_pick: {p.name}'s generation table (hello arena gens_mem) has {int(gm[1])} bytes, its "
                f"{sum(int(n) for n in ns.values())} carved slots need {need}")

    @staticmethod
    def _mem_meta(ar) -> dict:
        """READY's arena entry: "mem" and "device" of a device arena (hello arena "mem" VRAM); {} for any other."""
        a = ar.owner.arena or {}
        return {"mem": "VRAM", "device": int(a["device"])} if a.get("mem") == "VRAM" else {}

    def _carve_slots(self, size: int) -> tuple:
        """(slots per layer group, unified or None) of ``size`` bytes. Like the whole-head ranks' arenas: in their
        chunks when theirs are unified, else with the window share of bytes of theirs (default 1/4,
        TRTLLM_ATRIUM_HOST_WIN_FRAC's default). By grouped KV buffers (CAP_GROUPED_REGIONS): split by that share, never
        in chunks (_regions lays each group's regions out)."""
        ref, pb = self._carve_ref, self.page_bytes
        if self._carve_bufs and not self._carve_lg:  # (by KV buffer: whole blocks of their page bytes, _regions)
            return {self.fa_lg: int(size) // sum(self._carve_bufs.values())}, None
        if ref and ref.get("unified") and not self._carve_lg:
            chunk = int(ref["unified"]["chunk"])
            n = int(size) // chunk
            return {lg: n * (chunk // b) for lg, b in pb.items()}, {"chunk": chunk}
        win = pb[self.win_lg] if self.win_lg is not None else 0
        frac = 0.25
        if ref and win:
            nb = {int(lg): int(n) * pb[int(lg)] for lg, n in ref["num_slots"].items() if int(lg) in pb}
            if sum(nb.values()):
                frac = nb.get(self.win_lg, 0) / sum(nb.values())
        n_win = int(int(size) * frac) // win if win else 0
        ns = {self.fa_lg: (int(size) - n_win * win) // pb[self.fa_lg]}
        if win:
            ns[self.win_lg] = n_win
        return ns, None

    # ------------------------------------------------------------------------------------------ the build
    def _gens_check(self, parts) -> None:
        """read_at_pick on: every writer and reader keeps the generations (a process without would write a slot's
        bytes under its old value, or read without checking), and every arena has one table per slot (a unified
        arena's groups share bytes; a gang slot is a slot of every member's arena). Else the build refuses."""
        if not self.slot_gens:
            return
        for p in parts:
            if p.role != P.HOSTD and not p.declares(P.CAP_SLOT_GENS):
                raise Refusal(f"read_at_pick: {p.name} does not keep host-slot generations ({P.CAP_SLOT_GENS})")
        for ar in self.arenas:
            if isinstance(ar, Gang) or ar.chunks is not None:
                raise Refusal(f"read_at_pick: arena {ar.idx} of {ar.owner.name} is a unified or gang arena, whose "
                              "slots have no generation of their own")
            if ar.owner.role != P.HOSTD and not self._own_table(ar):
                raise Refusal(f"read_at_pick: {ar.owner.name}'s arena declares no generation table for its slots")
            why = self._gens_short(ar.owner, ar.num_slots)
            if why:
                raise Refusal(why)

    @staticmethod
    def _own_table(ar):
        """A rank's own arena's declared table, [[lg, address], ...], when it covers every group; else None."""
        t = (ar.owner.arena or {}).get("gens")
        return t if t and {int(lg) for lg, _ in t} >= set(ar.num_slots) else None

    def _gens_meta(self, ar) -> dict:
        """READY's arena entry: "gens" [[lg, address], ...] with read_at_pick (a host daemon's at its arena's end)."""
        if not self.slot_gens or isinstance(ar, Gang):
            return {}
        if ar.owner.role == P.HOSTD:
            gm = (ar.owner.arena or {}).get("gens_mem")  # (a device arena's table: host memory of its own)
            return {"gens": SG.layout(ar.num_slots, int(gm[0]) if gm else
                                      ar.base + ar.size - SG.table_bytes(ar.num_slots))}
        t = self._own_table(ar)
        return {"gens": [[int(lg), int(a)] for lg, a in t]} if t else {}

    # ------------------------------------------------------------------------------------------ generations
    def _gen_values(self, idx: int, lg: int) -> np.ndarray:
        n = int(self.arenas[idx].num_slots[lg])
        v = self._gens.setdefault(idx, {}).get(lg)
        if v is None or v.size != n:  # (a new arena, or one whose process came back with another size)
            v = self._gens[idx][lg] = np.zeros(n, np.uint64)
        return v

    def _dst_gens(self, lg: int, gslots) -> dict:
        """A move into host slots ``gslots`` (global, just allocated): their new generations, {"dst_gens": ...} for
        its ORDERS entry ({} off)."""
        if not self.slot_gens:
            return {}
        g = np.asarray(gslots, np.int64)
        vals = np.arange(self._gen_next, self._gen_next + g.size, dtype=np.uint64)
        self._gen_next += int(g.size)
        arena, slot = P.split_global_slot(g)
        for a in np.unique(arena).tolist():  # (one arena, or the few a spread allocation took)
            m = arena == a
            self._gen_values(int(a), lg)[slot[m]] = vals[m]
        return {"dst_gens": P.pack(vals, np.uint64)}

    def _gens_of(self, lg: int, gslots) -> np.ndarray:
        """The generations the service gave host slots ``gslots`` last."""
        g = np.asarray(gslots, np.int64)
        out = np.zeros(g.size, np.uint64)
        arena, slot = P.split_global_slot(g)
        for a in np.unique(arena).tolist():
            m = arena == a
            out[m] = self._gen_values(int(a), lg)[slot[m]]
        return out

    def _gens_label(self, loc, kind: str, slots) -> dict:
        """A load's "gens" when it reads host location ``loc``'s blocks (``kind`` fa or snap) with read_at_pick, else
        {}."""
        if not self.slot_gens or loc.kind != "host":
            return {}
        return {"gens": P.pack(self._gens_of(self.fa_lg if kind == "fa" else self.win_lg, slots), np.uint64)}
