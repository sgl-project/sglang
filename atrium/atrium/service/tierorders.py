# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The tier service's move methods, selected once at the directory build.

Tier pulls collect one completion per member; landing grants and host-slot accounting accompany those moves.
The ordinary service keeps its plain move methods when its negotiated tier policy is off.
"""

from typing import Dict

import numpy as np

from atrium.service import hungmoves
from atrium.service import protocol as P
from atrium.service.epochs import ExportEpochs
from atrium.service.membership import Membership
from atrium.service.orders import Orders, dropped_again

SLOT_WAIT_MS = (100, 500, 1000, 2000, 5000, 10000, 20000)  # (diagnostic) edges of the host-slot wait histogram


def victims_hold(loc, drops, slots) -> np.ndarray:
    """Which of a landed move's ``slots`` at ``loc`` a victim holds that the same call's settle chose among the landed
    blocks: ``drops`` (its completion's) has the victim's copy to the P tier, no Drop, until that copy ends."""
    got = [np.asarray(c.slots, np.int64) for d in drops if getattr(d, "tier_chain", False) and d.src is loc
           for c in d.run.ext if c.loc.loc is loc and c.slots is not None]
    return np.isin(slots, np.concatenate(got)) if got else np.zeros(len(slots), bool)


class TierOrders:
    """Tier pull completion, routing and host-slot waits."""

    def _lose(self, p, why, now, out):
        """Unused landing permission belongs to this process incarnation, never its replacement."""
        if self.tier_grant_on and p.loc is not None and self.core.ls[p.loc].tier:
            self.tier_landings.pop(p.loc.id, None)
            self.tier_asks_out.pop(p.loc.id, None)
            self.core.ls[p.loc].tier_grant = 0
        result = Membership._lose(self, p, why, now, out)
        for mid, (mv, _) in list(self.tier_sources.items()):
            if mv.done:
                self._tier_unwatch(mid)
        return result

    def _abort(self, mv, per):
        Orders._abort(self, mv, per)
        if mv.id in self.tier_sources and mv.done:
            if mv.id in self.moves:
                self.void_moves.add(mv.id)
            self._tier_unwatch(mv.id)

    def _host_drop_kept(self, d, lg, per):
        """An abandoned rescue may read reused bytes only into a destination that can never become visible.
        Its grant therefore does not quarantine its source; every other overlapping reader keeps its protection."""
        if not self.validate_epoch or not self._open_grants:
            return ExportEpochs._host_drop_kept(self, d, lg, per)
        s = np.asarray(d.slots, np.int64)
        over = self._open_over(d.loc.id, s)
        ar = P.split_global_slot(np.where(s >= 0, s, 0))[0]
        free = np.ones(s.size, bool)
        for name, (o, ep, keys) in over.items():
            keys = {k for k in keys if not (k[0] == "move" and k[1] in self.void_moves and k[1] in self.tier_pulls)}
            if not keys:
                continue
            read = np.zeros(s.size, bool)
            for lid, ow, _, sl in (e for k in keys for e in self._open_grants[k]):
                if lid == d.loc.id and ow is o:
                    read |= np.isin(s, sl)
            mine = read & (s >= 0) & np.fromiter((self.arenas[int(a)].owner is o for a in ar), bool, s.size)
            if mine.any():
                self._quarantine.append([o, ep, lg, s[mine], keys])
                free &= ~mine
                per.setdefault(o.name, {"moves": [], "drops": []})["invalidate_export"] = True
                self.counters["epoch_host_blocks_kept"] += int(mine.sum())
        if not free.all():
            self._route_items(hungmoves.recap(self, s[~free]), per)
        return s[free]

    def _on_done(self, name, msg, now, out):
        mid = int(msg["id"])
        if mid < 0:  # (a secure's; one no longer listed was answered after its pin's time-out, _pins_unanswered)
            if mid in self.secures:
                self._secure_done(mid, bool(msg.get("ok", False)), out)
            else:
                self.counters["secure_done_late"] += 1
            return
        if mid in self.tier_pulls or mid in self.tier_fetches:  # (each tier ctx member answers its own: ctxtier.py)
            self._tier_done(name, mid, msg, now, out)
            return
        ent = self.moves.get(mid)
        if ent is not None and not hungmoves._from_writer(self, mid, ent, name, msg):
            self.counters["done_foreign"] += 1  # (only the participant a move was ordered to settles it)
            return
        if (msg.get("hung") or msg.get("ended") or mid in self.hung_moves) and hungmoves.on_done(self, name, mid, msg, out):
            return  # (policy move_deadline_s: a transfer its mover gave up waiting for, or that ended since)
        ent, void = self._unlist_move(self.moves, mid)
        if ent is None:
            self.counters["done_unknown"] += 1
            return
        if self._open_grants:
            self._epoch_settle(("move", mid), out)
        if mid in self.part_of:
            self._part_done(mid, bool(msg.get("ok", True)), out, msg)
            return
        self._move_done(mid, ent, bool(msg.get("ok", True)), msg, now, out, void)

    def _move_done(self, mid, ent, ok, msg, now, out, void=False):
        """Move ``mid`` (``ent``) ended, ``ok`` or not. ``void``: its source pages were released under it
        (_void_released): it fails, ok or not."""
        mv, dst_slots, _ = ent
        ok = ok and not void
        core = self.core
        dst_st = core.ls[mv.dst]
        pulled = dst_slots is None  # a pull into a ctx GPU: the slots come from its rank
        if pulled:
            dst_slots = P.unpack(msg["slots"]) if ok and msg.get("slots") is not None else np.empty(0, np.int64)
            if ok and dst_slots.size != (mv.b - mv.a if mv.kind == "fa" else len(mv.snap.slots or ())):
                ok = False
                self.counters["pull_bad_slots"] += 1
        if ok:
            done = P.SlotList(dst_slots)
            if pulled:
                # (FA blocks here: without ctx_tier_peers only this ctx reads them, with no grant; a snapshot, anyone)
                if self.tier_peers_on or mv.kind != "fa":
                    done = self._labelled(ent[2], msg, done, msg if self.tier_peers_on else None)
            elif mv.dst.kind == "host":
                done = self._reserved_labels(mv.id, done)
            self.counters[f"move_{mv.reason}_done"] += 1
            self.counters[f"move_{mv.reason}_bytes"] += mv.nbytes
            if self._detail is not None:  # (--stats-detail: reasons x locations, both fixed sets)
                self.counters[f"move_{mv.reason}_bytes_to_{mv.dst.name}"] += mv.nbytes
            if mv.kind == "fa":
                drops = core.complete(mv, now, slots=done)
                # blocks whose main copy had changed meanwhile were not moved: their host slots go back (a block
                # landed and dropped again by the same call is its Drop's to free)
                used = np.zeros(mv.b - mv.a, bool)
                for c in mv.run.ext:
                    if c.loc is dst_st and c.slots is not None and c.a < mv.b and c.b > mv.a:
                        x, y = max(c.a, mv.a), min(c.b, mv.b)
                        used[x - mv.a:y - mv.a] = (np.asarray(c.slots, np.int64)[x - c.a:y - c.a]
                                                   == dst_slots[x - mv.a:y - mv.a])
                if (~used).any():
                    used |= dropped_again(mv.dst, "fa", drops, dst_slots) | victims_hold(mv.dst, drops, dst_slots)
                if (~used).any():
                    self.counters["move_unused_blocks"] += int((~used).sum())
                    self._free_dst(mv, self.fa_lg, dst_slots[~used], pulled, out)
                if core.pc.move_leased and mv.src.kind == "gpu" and mv.reason != "stage":
                    self._repoint_readers(mv, out)  # (a push's staged copy is its grant's alone)
                self._flip_ready_offer(mv, now, out)
            else:
                sn = mv.snap
                ss = done
                drops = core.complete(mv, now, slots=ss)
                if not (sn.loc is dst_st and sn.slots is ss) and not dropped_again(mv.dst, "snap", drops,
                                                                                  dst_slots).any():
                    self._free_dst(mv, self.win_lg, dst_slots, pulled, out)
            self._route(drops, out)
        else:
            self._move_labels.pop(mv.id, None)
            self.counters[f"move_{mv.reason}_failed"] += 1
            stale = None if mv.done else msg.get("stale")  # (given up before: of a listing that is gone)
            self._route(core.abort(mv), out)
            if stale is not None:  # (listed pages that hold other blocks: never moved, never read again)
                self._drop_lost(self.by_loc[mv.src.id], stale, now, out, runs=[mv.run])
            drops = core.drop_failed_snap(mv, void) if mv.kind == "snap" and mv.src.kind == "gpu" else None
            if drops is not None:  # (not moved again: it goes, its pages once no lease reads them; plans voided)
                self.counters["snap_dropped_move_failed"] += 1
                self._void_readers(self.by_loc[mv.src.id], out, {int(v) for v in mv.snap.slots}, kind="snap")
                self._route(drops, out)
            if not pulled:  # a failed pull's rank gave its lent pages back itself
                self._free_host(self.fa_lg if mv.kind == "fa" else self.win_lg, dst_slots)
        self._resolve_waiters(mid, ok, out)
        self._retry_slot_waits(out)
        if mv.reason == "stage":
            self._stage_reports(out)  # (prefix streaming: STAGED once its request's staging moves all ended)

    def _wait_slots(self, mv, per, t0=None):
        """A move into a host that has no free slots yet: it waits if a move out of that host is running (its slots
        come back when it ends), else it is given up (two full hosts moving into each other would wait forever).
        A tier move's end returns no slot a write could wait for: a rescue owns none, and a chain eviction's copy
        keeps its victim's slots until the directory gives them to a write, in the call that needs them (a write
        that still finds none counts move_no_host_slots_tier_held: the directory and the allocator disagree)."""
        node = mv.dst.node
        outs = [m for m, _, _ in self.moves.values() if m.src.kind == "host" and m.src.node == node]
        tier = sum(1 for m in outs if self.core.ls[m.dst].tier) if self.tier_on and outs else 0
        if len(outs) > tier:
            self.counters["move_waits_host_slots"] += 1  # (every try; a move's first: move_slot_waits, by destination)
            if not self._slot_retry:
                self.counters["move_slot_waits"] += 1
                self.counters[f"move_slot_waits_{mv.dst.name}"] += 1
            self.slot_waits.append((mv, self._now if t0 is None else t0))
            return
        if tier:  # (only ordinary moves can return slots)
            self.counters["move_no_host_slots_tier_held" if self.tier_chain_on else "move_no_host_slots_tier_out"] += 1
        self.counters["move_no_host_slots"] += 1
        # by source (gpu: a demotion or spill; host: host -> host): the node had fewer free slots than the unit
        self.counters[f"move_no_host_slots_{mv.src.kind}"] += 1
        self._abort(mv, per)

    def _retry_slot_waits(self, out):
        if not self.slot_waits:
            return
        waits, self.slot_waits = self.slot_waits, []
        per: Dict[str, dict] = {}
        for mv, t0 in waits:
            if mv.done:  # (settled meanwhile: its bytes were lost)
                self.counters["move_slot_wait_settled"] += 1
                self.counters["move_slot_wait_settled_bytes"] += mv.nbytes
                continue
            if self._now - t0 > self.slot_wait_s:
                self.counters["move_no_host_slots"] += 1
                self.counters["move_no_host_slots_timeout"] += 1
                self._abort(mv, per)
                continue
            n, na, self._slot_retry = len(self.slot_waits), len(self._aborted), True
            self._route_move(mv, per)
            self._slot_retry = False
            if len(self.slot_waits) > n:  # still waiting: keep its first try
                self.slot_waits[-1] = (mv, t0)
            elif len(self._aborted) == na:  # (diagnostic: it got its slots; its wait in ms, disjoint buckets)
                ms, c = int((self._now - t0) * 1e3), self.counters
                c["move_slot_wait_ms_le_" + next((str(e) for e in SLOT_WAIT_MS if ms <= e), "inf")] += 1
                c["move_slot_wait_ms_sum"] += ms
                c[f"move_slot_wait_ms_sum_{mv.dst.name}"] += ms
        for name, m in per.items():
            out.append((name, dict(m, t=P.ORDERS)))

    def _route_pull(self, mv, per):
        """ctx VRAM pool: a unit moves into a ctx GPU (from a host: C2C / fabric / NIC; from a gen GPU: NIC). The
        destination rank lends itself pages outside its reuse tree, copies the bytes in and reports their slots."""
        if mv.done:
            self._tier_unwatch(mv.id)
            return
        if self.tier_grant_on and self.core.ls[mv.dst].tier:
            self._route_credited_pull(mv, per)
            return
        self._route_lead_pull(mv, per)

    def _route_lead_pull(self, mv, per):
        """_route_pull's order to the destination's participant (a ctx group's leader) alone; returns it, None when
        the move was given up."""
        src, dst = mv.src, mv.dst
        dp = self.by_loc.get(dst.id)
        src_slots = self._src_slots(mv)
        if dp is None or dp.role != "ctx" or src_slots is None:
            self.counters["move_pull_unsupported"] += 1
            self._abort(mv, per)
            return None
        granted, ep = self._move_grant(dp, mv, src_slots)
        if not granted:
            self._abort(mv, per)
            return None
        mv.tier_sent = True
        self.moves[mv.id] = (mv, None, dp)
        once = self._tier_sent(mv) if self.tier_on else {}
        self._epoch_record(("move", mv.id), src.id, src_slots, ep)
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters["move_pull_sent"] += 1
        m = per.setdefault(dp.name, {"moves": [], "drops": []})
        m["moves"].append({"id": mv.id, "kind": mv.kind, "reason": mv.reason, "src": src.id, "dst": dst.id,
                           "op": "pull", "src_slots": P.pack(src_slots), **({"epochs": ep} if ep else {}),
                           **self._read_boots(dp, src.id, src_slots), **once})
        return m["moves"][-1]
