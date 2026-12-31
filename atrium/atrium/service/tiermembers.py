# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compact peer-tier PLAN assembly from the immutable spans recorded at landing."""
import numpy as np

from atrium.core.types import gc_untrack
from atrium.service import protocol as P


def index_members(index, slots, first):
    """One lookup at the beginning of a requested span recovers its original member-table columns. The slots of each
    contiguous run share one entry (first, column of its first slot, its first slot, its end): slot s is at column
    column + s - first slot (``span_column``). Each entry is untracked (ints only, so no cycle can pass through it):
    the index then holds no tracked value and stays out of the collector, else each insert would re-track the whole
    index and the next collection would walk every SID in it."""
    cuts = np.r_[0, np.flatnonzero(np.diff(slots) != 1) + 1, len(slots)].tolist()
    for a, b in zip(cuts[:-1], cuts[1:]):
        s, end = int(slots[a]), int(slots[b - 1]) + 1
        ref = (first, a, s, end)
        gc_untrack(ref)
        index.update(dict.fromkeys(range(s, end), ref))


def span_column(ref, sid):
    """The member-table column of slot sid in its index entry ref (index_members)."""
    return ref[1] + sid - ref[2]


def member_slots(self, reader, loc_id, sl, whole=False):
    """Scatter source spans once; do not rediscover pulls or make one full-request mask per pull. ``whole``: the
    reader reads every member's pages (a gen: gen_land_tier), not only its own member's. With tier_sid_words the
    members' labels carry no hold: the reader checks each page's word against the SID it reads there (READY
    "tier_sid_words"), so an owner without page words, or a reader that does not check them (no page_tokens, or a
    ctx that does not read at its pick), gets no grant (tier_peer_refused_sid_words)."""
    st = self.core.states[loc_id]
    if not st.tier or reader.loc is not None and reader.loc.id == loc_id:
        return {}
    words = self.core.pc.tier_sid_words
    if words and not (reader.declares(P.CAP_PAGE_TOKENS) and (reader.role == "gen" or self.slot_gens
                                                             and self._at_pick(reader))):
        self.counters["tier_peer_refused_sid_words"] += 1
        return None
    sl = np.asarray(sl, np.int64)
    index, live = self.tier_page_index.get(loc_id, {}), self.core._tier_sids[st]
    tab, labels = self.tier_pages.get(loc_id, {}), self.tier_labels.get(loc_id, {})
    stages = len(self._group_of(self.by_loc[loc_id] if whole else reader) or (reader,))
    pages, members, seen = np.empty((stages, len(sl)), np.int64), None, set()
    cuts = np.r_[0, np.flatnonzero(np.diff(sl) != 1) + 1, len(sl)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        while a < b:
            sid = int(sl[a])
            ref = index.get(sid)
            if ref is None:
                self.counters["tier_peer_refused"] += 1
                return None
            first, end, column = ref[0], ref[3], span_column(ref, sid)
            n = min(int(b - a), end - sid)
            pg, lab = tab[first], labels.get(first)
            if len(pg) != stages or lab is None or not all(s in live for s in range(sid, sid + n)):
                self.counters["tier_peer_refused"] += 1
                return None
            pages[:, a:a + n] = pg[:, column:column + n]
            if first not in seen:
                if members is None:
                    members = [{"name": name, "epoch": {"source_process": process, "export_epoch": epoch,
                                                         "holds": []}}
                               for name, process, epoch, *_ in lab]
                for m, (name, process, epoch, slot, gen) in zip(members, lab):
                    ep = m["epoch"]
                    if m["name"] != name or ep["export_epoch"] != epoch or ep["source_process"] != process:
                        self.counters["tier_peer_refused"] += 1
                        return None
                    if not words:
                        ep["holds"].append([slot, gen])
                    elif "page_address" not in (getattr(self.parts.get(name), "tier_epoch", None) or {}):
                        self.counters["tier_peer_refused_sid_words"] += 1
                        return None
                seen.add(first)
            a += n
    self.counters["tier_peer_grants"] += 1
    return {"member_slots": [P.pack(x) for x in pages], **({"members": members} if members else {})}
