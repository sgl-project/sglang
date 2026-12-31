# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner boots: what the service tells a reader that declares ``owner_boot`` (protocol CAP_OWNER_BOOT) of the
processes whose memory it reads.

A participant's boot names its process (its hello's "boot": a repeated hello of one process is not a restart). A
reader reads another process's memory through a handle it made earlier: a peer GPU's pools imported from PEER_EXPORT,
a host arena mapped or connected from READY. When that process is replaced by a new one under its name, the handle
still maps the old process's memory (or nothing), and the new process's READY, its PEER_EXPORT and a plan granted
against it can reach the reader in any order. So the reader checks what it was granted against, never what is current:
- READY gives each location, arena and readable instance member its owner's "boot", and PEER_EXPORT the exporter's
  ("export_boot"): the reader labels each handle with the boot of the process whose memory it maps;
- every read granted to it carries "boots", {owner name: boot}, keyed by the physical owner of the bytes, like the
  export epoch's "epochs" (service/epochs.py) and apart from them: PLAN loads and replace parts, and the moves another
  process's bytes are read for (a pull, a host read). A host read can span the arenas of several owners, and a group's
  location (an attention-TP instance's GPU, a gang arena) names every member;
- the reader refuses a read whose owner the grant does not name, or whose handle was made under another boot: a plan
  computes, a move is given up.
Nothing here for a reader that does not declare it: its messages are as before.

Writes carry no boots: the directory needs none for them. A move that writes into another process's memory (a
demotion or spill into another rank's or a host daemon's arena, a host write) is given up when the owner of its
destination is lost, a new process under its name included (membership._lose: the core aborts it; its destination
slots in the lost arena are marked LOST_SLOT, membership._disown). Its late DONE, ok or not, then records no copy and
frees none of the new arena's slots, so the directory never says the new process holds bytes it does not.
No move writes into another process's GPU (a pull is run by its destination).
What the directory cannot see is where a late write lands. Posted through the mapping or connection the writer held
when it was ordered, it lands in the memory of the process it was ordered for. That process may be the one that said
hello again (it only lost its session), so the new arena hands out none of the slots earlier reads and writes still use
before those end (epochs._hold_open). A writer that posts only after it applied the new
process's READY would write the new process's arena, at slots its allocator may have handed out again. That is the
writer's to refuse."""

import numpy as np

from atrium.service import protocol as P
from atrium.service.instance import Gang

__all__ = ["OwnerBoots", "merge_owner_boots"]


def merge_owner_boots(grants) -> dict:
    """The physical owners of one read attempt; conflicting boots for one owner cannot describe a valid read."""
    merged = {}
    for grant in grants:
        if not isinstance(grant, dict):
            raise TypeError("owner grants are not a map")
        for owner, boot in grant.items():
            if owner in merged and merged[owner] != boot:
                raise ValueError(f"{owner}: conflicting grants in one plan")
            merged[owner] = boot
    return merged


class OwnerBoots:
    """A mixin of ``AtriumService`` (service.py)."""

    @staticmethod
    def _boot_meta(reader, owner, key: str = "boot") -> dict:
        """``{key: owner's boot}`` for a reader that declares owner_boot; {} otherwise (the message as before)."""
        if reader is None or owner is None or not reader.declares(P.CAP_OWNER_BOOT):
            return {}
        return {key: owner.boot}

    def _read_boots(self, reader, loc_id: int, slots) -> dict:
        """``{"boots": {owner name: boot}}`` of the processes whose bytes a read of ``slots`` at location ``loc_id``
        reads (a GPU location's rank, or every member of an instance's; a host block's arena owner, or every member of
        a gang arena), for a reader that declares owner_boot; {} otherwise."""
        if not reader.declares(P.CAP_OWNER_BOOT):
            return {}
        q = self.by_loc.get(loc_id)
        if q is not None:
            owners = (self.instances.get(q.instance["name"]) if q.instance else None) or [q]
        else:
            owners = []
            for a in np.unique(P.split_global_slot(np.asarray(slots, np.int64))[0]).tolist():
                arena = self.arenas[int(a)]
                owners.extend([m.owner for m in arena.members] if isinstance(arena, Gang) else [arena.owner])
        return {"boots": {o.name: o.boot for o in owners}}
