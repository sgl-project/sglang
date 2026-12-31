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
"""The core's orders and what comes back: each move and drop routed to the process that runs it (a move split per
destination arena, a pull, a move waiting for host slots), moves done (whole or by parts) and the
admissions waiting on them (parked behind a main copy, or behind the request computing their blocks: the in-flight
dedupe), host slots allocated and freed, and the ranks' FREE and CONFIG reports.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from typing import Dict, Optional

import numpy as np

from atrium.service import protocol as P
from atrium.service import hungmoves
from atrium.service.dedupe import Dedupe
from atrium.service.hostslots import room_order, sorted_unique
from atrium.service.plancount import miss_reason, park_class  # (both also imported from here: flow.py, tierpick.py)
from atrium.service.records import LOST_SLOT
from atrium.service.spillparts import SpillParts



def dropped_again(loc, kind, drops, slots) -> np.ndarray:
    """Which of a move's destination ``slots`` a Drop of ``kind`` at ``loc`` among ``drops`` (its completion's) frees:
    the core registered them on the copy it landed, and the same call's settle (the host pool's, the tier's) dropped
    that copy again, so its Drop is their owner, not the move's unused slots."""
    got = [np.asarray(d.slots, np.int64) for d in drops  # (the settle's own moves, a spill room woke, are among them)
           if type(d).__name__ == "Drop" and d.loc is loc and d.kind == kind and d.slots is not None]
    return np.isin(slots, np.concatenate(got)) if got else np.zeros(len(slots), bool)


class Orders(Dedupe, SpillParts):
    """The routing of the core's orders and their results."""

    def _park_verdict(self, keys, plan, cut0, until, now) -> bool:
        """Whether an admit whose probe lookup gave `plan` parks (again): cut at an excluded location, its wait not run
        out, and no request still decoding there but the chain's own previous turn (D7, `_cut_by_another`). The probe's
        cuts (lookup_cut_excluded from cut0 on) are counted when the admit is answered."""
        cut = plan.cut is not None
        self.core.reset_counter("lookup_cut_excluded", cut0)
        park = cut and (until is None or now < until) and not self._cut_by_another(keys, plan)
        if cut and until is None and not park:
            self.counters[f"admit_not_parked_{park_class(self.core, plan)}"] += 1
        return park

    def _park_ended(self, msg, until, now, end=None) -> None:
        """A parked admit leaves the wait: answered (cleared or timed out), or `end` (cancelled, its rank lost)."""
        cls = msg.get("_park_cls", "na")
        self.counters[f"admit_park_{end or ('timeout' if now >= until else 'cleared')}_{cls}"] += 1
        # parked behind running requests only as their chain's next turn: they ended on their gen, only GEN_DONE is on
        # the way. A longer wait says one was not (another session whose first turn was the same prompt)
        if not cls.endswith("_rest") and now - (until - self.excluded_wait_s) > 0.1:
            self.counters["admit_park_prefix_over_100ms"] += 1

    def _unpark(self, gone, end, now) -> int:
        """Remove the parked admits `gone(name, msg)` selects, each ended as `end`; returns how many."""
        keep = []
        for n, m in self.parked:
            if gone(n, m):
                self._park_ended(m, m["_parked_until"], now, end)
            else:
                keep.append((n, m))
        n, self.parked = len(self.parked) - len(keep), keep
        return n

    def _cut_by_another(self, keys, plan) -> bool:
        """D7: a request running at the cut's location holds the cut block and is not the chain's own previous turn
        (whose prompt is a prefix of this one, and which ended on its gen before this turn was sent: only its GEN_DONE
        is on the way). Nothing this request waits for ends another's decode."""
        if self.core.cut_running_end(plan) is None:
            return False
        x, loc, kx = plan.cut[1], self.core.cut_location(plan), bytes(keys[plan.cut[1]])
        holders = [r for r in self.reqs.values() if not r.finished and r.claimed is not None and r.claimed.loc is loc
                   and len(r.keys) > x and bytes(r.keys[x]) == kx]
        return not holders or any(len(r.keys) > len(keys) or any(bytes(a) != bytes(b) for a, b in zip(r.keys, keys))
                                  for r in holders)

    # ------------------------------------------------------------------------------------------ moves / capacity
    def _on_done(self, name, msg, now, out):
        mid = int(msg["id"])
        if mid < 0:  # (a secure's; one no longer listed was answered after its pin's time-out, _pins_unanswered)
            if mid in self.secures:
                self._secure_done(mid, bool(msg.get("ok", False)), out)
            else:
                self.counters["secure_done_late"] += 1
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

    def _unlist_move(self, table, mid):
        """Takes ``mid``'s entry out of ``table`` (self.moves, self.hung_moves or self.split_moves); every entry leaves
        them here. A root move then in none of the three is over (ended, given up, or its kept destination gone back):
        its void mark goes with it (check_moves). (entry or None, whether it was void.)"""
        ent = table.pop(mid, None)
        void = mid in self.void_moves and not (mid in self.moves or mid in self.hung_moves or mid in self.split_moves)
        if void:
            self.void_moves.discard(mid)
        return ent, void

    def check_moves(self) -> None:
        """Invariant (tests): a void mark names a listed move, running, hung or kept, or split (_unlist_move)."""
        live = self.moves.keys() | self.hung_moves.keys() | self.split_moves.keys()
        assert self.void_moves <= live, ("void marks of moves no table lists", self.void_moves - live)

    def _part_done(self, pid, ok, out, msg=None):
        """One part of a split move ended (``ok``: its copy completed): the move ends with its last part, as one move
        with all its destination slots (any part failed: the move failed, all its slots go back) and the source pages
        its parts' DONEs named "stale" (dropped as for a move in one part)."""
        mid = self.part_of.pop(pid)
        sp = self.split_moves[mid]
        sp["left"].discard(pid)
        sp["ok"] = sp["ok"] and ok
        if msg is not None and msg.get("stale") is not None:
            sp.setdefault("stale", []).append(P.unpack(msg["stale"]))
        if "done" in sp:  # (an instance's spill: when each member's part waited, copied, and ended)
            sp["done"].append(self._now)
            if msg is not None and "tq" in msg:
                sp["tq"].append(float(msg["tq"]))
                sp["tc"].append(float(msg["tc"]))
        if sp["left"]:
            return
        _, void = self._unlist_move(self.split_moves, mid)
        if sp.get("given_up"):  # (hungmoves.held counted its destination until now: the slots go back below)
            self._route(hungmoves.recap(self, sp["dst"]), out)
        if sp.get("leader") is not None and not self.parts[sp["leader"]].lost:
            out.append((sp["leader"], {"t": P.ORDERS, "moved": [mid]}))  # (an instance's spill: every part ended)
            hungmoves.spill_measured(self, sp)
        stale = {"stale": P.pack(np.concatenate(sp["stale"]))} if "stale" in sp else {}
        self._move_done(mid, (sp["mv"], sp["dst"], None), sp["ok"], stale, self._now, out, void)

    def _note_chain_end(self, r, now) -> None:
        """An instance's request ended (GEN_DONE): its prompt's last block key, for the next turn's arrival; and the
        parked admits that were waiting for it (admitted before the GEN_DONE)."""
        k = min(int(r.k or len(r.keys)), len(r.keys))
        if not k:
            return
        key = bytes(r.keys[k - 1])
        self._chain_end[key] = now
        while len(self._chain_end) > 100000:
            self._chain_end.popitem(last=False)
        t = self._parked_at.pop(key, None)
        if t is not None:
            self.inst_ms["admit_before_gen_done"].add((now - t) * 1e3)

    def _note_park(self, keys, plan, msg, now, parked: bool) -> None:
        """An admit cut at an instance's main copy: its first park (the cut chain's key, for _note_chain_end), or
        the end of its park (how long it waited; whether its wait ran out)."""
        if msg.get("_parked_until") is None:
            m = int(plan.matched_blocks if plan.cut is None else plan.cut[0])  # (the chain's end, past the cut)
            key = bytes(keys[m - 1]) if m else None
            if parked and key is not None and key not in self._chain_end:
                self._parked_at[key] = now
                while len(self._parked_at) > 100000:
                    self._parked_at.popitem(last=False)
        elif not parked:
            t0 = msg["_parked_until"] - self.excluded_wait_s
            self.inst_ms["admit_parked"].add((now - t0) * 1e3)
            if now >= msg["_parked_until"]:
                self.counters["admit_park_timeout"] += 1

    def _note_next_turn(self, keys, plan, msg, now) -> None:
        """An admit (its first pass) of a chain whose previous turn ended on an instance: the gap since its GEN_DONE."""
        m = int(plan.matched_blocks)
        if m and msg.get("_parked_until") is None:
            t = self._chain_end.get(bytes(keys[m - 1]))
            if t is not None:
                self.inst_ms["next_turn_after_gen_done"].add((now - t) * 1e3)

    def _move_done(self, mid, ent, ok, msg, now, out, void=False):
        """Move ``mid`` (``ent``) ended, ``ok`` or not. ``void``: its source pages were released under it
        (_void_released): it fails, ok or not."""
        mv, dst_slots, _ = ent
        ok = ok and not void
        core = self.core
        pulled = dst_slots is None  # a pull into a ctx GPU: the slots come from its rank
        if pulled:
            dst_slots = P.unpack(msg["slots"]) if ok and msg.get("slots") is not None else np.empty(0, np.int64)
            if ok and dst_slots.size != (mv.b - mv.a if mv.kind == "fa" else len(core.snap_view(mv.snap).slots or ())):
                ok = False
                self.counters["pull_bad_slots"] += 1
        if ok:
            done = P.SlotList(dst_slots)
            done = (self._labelled(ent[2], msg, done) if pulled else
                    self._reserved_labels(mv.id, done) if mv.dst.kind == "host" else done)
            self.counters[f"move_{mv.reason}_done"] += 1
            self.counters[f"move_{mv.reason}_bytes"] += mv.nbytes
            if self._detail is not None:  # (--stats-detail: reasons x locations, both fixed sets)
                self.counters[f"move_{mv.reason}_bytes_to_{mv.dst.name}"] += mv.nbytes
            if mv.kind == "fa":
                drops = core.complete(mv, now, slots=done)
                # blocks whose main copy had changed meanwhile were not moved: their host slots go back (a block
                # landed and dropped again by the same call is its Drop's to free)
                used = core.landed_mask(mv, dst_slots)
                if (~used).any():
                    used |= dropped_again(mv.dst, "fa", drops, dst_slots)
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
                sv = core.snap_view(sn)
                if not (sv.loc is mv.dst and sv.slots is ss) and not dropped_again(mv.dst, "snap", drops,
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
                self._void_readers(self.by_loc[mv.src.id], out, {int(v) for v in core.snap_view(mv.snap).slots},
                                   kind="snap")
                self._route(drops, out)
            if not pulled:  # a failed pull's rank gave its lent pages back itself
                self._free_host(self.fa_lg if mv.kind == "fa" else self.win_lg, dst_slots)
        self._resolve_waiters(mid, ok, out)
        self._retry_slot_waits(out)
        if mv.reason == "stage":
            self._stage_reports(out)  # (prefix streaming: STAGED once its request's staging moves all ended)

    def _flip_ready_offer(self, mv, now, out) -> None:
        """gen_flip_ready: a move out of a gen GPU left its copy there as a secondary one; the gen's offer names it now,
        not at its next FREE, so a claim can take its pages at once."""
        if self.core.pc.gen_flip_ready and mv.src.kind == "gpu" and mv.src.role == "gen":
            p = self.by_loc.get(mv.src.id)
            if p is not None and not p.lost:
                self._offer(p, now, out)

    def _repoint_readers(self, mv, out) -> None:
        """move_leased: a move out of a gen GPU landed while plans still lease its source. Each such plan its ctx has
        not been answered about yet, of a ctx that declares CAP_PLAN_REPLACE, is told to read those blocks from the new
        copy (PLAN replace), which its lease holds too from now on (core lease_add: before the answer a claim could
        make that copy a secondary one and a spill take its slots). The answer ends the lease on the copy the plan does
        not read (_on_replanned); the gen's pages go once no lease holds them."""
        for lease, lo, hi in self.core.readers_of(mv.run, mv.a, mv.b, mv.src):
            ref = self.core.lease_ref(lease)
            r = self.reqs.get(ref) or self.orphans.get(tuple(ref.rsplit("@", 1)))
            if (r is None or r.lease is not lease or r.deferred is not None or r.ctx.lost
                    or not r.ctx.declares(P.CAP_PLAN_REPLACE)):
                continue
            sl = self._copy_slots(mv.run, lo, hi, mv.dst)
            if sl is None:
                continue
            gs = self._grants(self._plan_readers(r), mv.dst.id, sl, self._copy_labels(mv.run, lo, hi, mv.dst))
            if gs is None:
                continue  # (the plan keeps reading the old copy, which its lease holds)
            n = next(self._replan_ids)
            self._epoch_record(("plan", r), mv.dst.id, sl, gs[-1].get("epochs"))
            self.core.lease_add(lease, mv.run, lo, hi, mv.dst)
            self.replans[n] = (lease, mv.run, lo, hi, mv.src, mv.dst)
            self._send_order(r, [{"t": P.PLAN, "req": r.ref, "replace": {"n": n, "parts": [
                {"src": mv.dst.id, "a": lo, "b": hi, "slots": P.pack(sl), **g}]}} for g in gs], out, n)
            self.counters["replans_sent"] += 1

    def _void_pinned(self, now, out) -> None:
        """void_pinned_s: a gen GPU short of pages for that long, with no move out of it in flight, has its pages (or
        its demotion targets' slots) held by leases of plans its readers have not started, as far as the service
        knows. Each such plan of a ctx that declares CAP_PLAN_VOID_ACK, newest first until their bytes there cover the
        shortfall, is told it is void (PLAN void with "n"); the lease ends only on an ok answer (_on_replanned). One
        round per location per period: the next waits until the period passed again."""
        core = self.core
        for n in [n for n, e in self.voids.items() if e[1].released]:  # (no answer came before the lease ended)
            del self.voids[n]
            self.counters["pinned_void_late"] += 1
        for i in [i for i, x in self.void_kept.items() if x.released]:
            del self.void_kept[i]
        for loc, (t0, short) in list(self.short_since.items()):
            if not core.has_location(loc) or now - t0 < core.pc.void_pinned_s or core.outgoing_bytes(loc) > 0:
                continue
            self.short_since[loc] = (now, short)
            asked = {e[1].id for e in self.voids.values()} | self.void_kept.keys()
            got = 0.0
            for lease, ref, nb in core.pinned_leases(loc):  # (its plans' leases holding bytes there, newest first)
                if got >= short:
                    break
                if lease.id in asked:
                    continue
                r = self.reqs.get(ref) or self.orphans.get(tuple(ref.rsplit("@", 1)))
                if (r is None or r.lease is not lease or r.deferred is not None or r.ctx.lost
                        or not r.ctx.declares(P.CAP_PLAN_VOID_ACK)):
                    continue
                n = next(self._replan_ids)
                self.voids[n] = (r, lease, nb)
                self._send_order(r, {"t": P.PLAN, "req": r.ref, "q": 0, "loads": [], "void": True, "n": n}, out, n)
                self.counters["pinned_void_sent"] += 1
                got += nb

    def _on_voided(self, ent, msg, out) -> None:
        """The answer to a PLAN void with "n": ok, the request let go of its plan (it computes) and the lease ends;
        else its engine had taken the plan, and the lease stays until the read ends."""
        r, lease, nb = ent
        if lease.released or r.lease is not lease or not msg.get("ok"):
            self.counters["pinned_void_late"] += 1
            if not lease.released:
                self.void_kept[lease.id] = lease  # (its engine took the plan: not asked again)
            return
        if self._open_grants:
            self._epoch_settle(("plan", r), out)  # (nothing is read under the plan any more)
        self._route(self.core.void(lease), out)
        r.lease = None
        kept = self._landing.get((r.ctx.name, r.ref))
        if kept and r in kept:  # (kept past its end, _keep_landing: no member reports a plan let go)
            kept.remove(r)
            if not kept:
                del self._landing[(r.ctx.name, r.ref)]
        self.counters["pinned_void_ok"] += 1
        self.counters["pinned_void_bytes"] += int(nb)

    def _on_replanned(self, name, msg, now, out):
        """REPLANNED: whether the plan reads the new copy (ok: its lease on the old one ends) or had started on the old
        one (its lease on the new one ends; "mixed", readers that answered both ways: it keeps both). The answer to a
        PLAN void with "n" goes to _on_voided. Sent to several readers, the answers count as one (_replanned)."""
        msg = self._replanned(msg)
        if msg is None:
            return
        ent = self.voids.pop(int(msg["n"]), None)
        if ent is not None:
            self._on_voided(ent, msg, out)
            return
        ent = self.replans.pop(int(msg["n"]), None)
        if len(self.replans) > 4096:  # (answers that never came: their requests are long gone)
            self.replans = {k: v for k, v in self.replans.items() if not v[0].released}
        if ent is None or ent[0].released:
            self.counters["replan_late"] += 1
            return
        lease, run, lo, hi, src, dst = ent
        ok = bool(msg.get("ok"))
        if not msg.get("mixed"):
            self._route(self.core.lease_remove(lease, run, lo, hi, src if ok else dst), out)
        self.counters["replan_ok" if ok else "replan_mixed" if msg.get("mixed") else "replan_refused"] += 1
        self.counters["replan_blocks"] += (hi - lo) * ok

    def _free_dst(self, mv, lg, slots, pulled, out):
        """Destination slots a completed move did not use: back to the host allocator, or (a pull into a ctx GPU)
        a drop order to that rank."""
        if not pulled:
            self._free_host(lg, slots)
            return
        p = self.by_loc.get(mv.dst.id)
        if p is not None and len(slots):
            out.append((p.name, {"t": P.ORDERS, "moves": [], "drops": [
                {"kind": "fa" if lg == self.fa_lg else "snap", "slots": P.pack(np.asarray(slots, np.int64))}]}))

    def _resolve_waiters(self, mid, ok, out):
        """Admissions whose load reads the destination of move ``mid`` (ended, or given up)."""
        for r in self.waiting_on_move.pop(mid, ()):
            if r.deferred is None or r.finished:
                continue
            if ok and (r.securing or any(m.after is not None and not m.after.done for m in r.deferred[1].loads)):
                continue
            if not ok:
                self._answer_miss(r, out)  # (the move it was to read from failed or was given up: nothing is read)
                continue
            self._answer_admit(r, out)

    def _resolve_aborted(self, out):
        while self._aborted:
            self._resolve_waiters(self._aborted.pop(), False, out)

    def _on_free(self, name, msg, now, out):
        if self.core is None:
            return
        p = self.parts[name]
        if p.epoch is not None and (self.validate_epoch or p.loc in self._counted_locs):
            self._epoch_advance(p, msg, out)  # (every member reports its own; a host daemon its own)
            if self.slot_gens and msg.get("holds"):  # (read_at_pick: holds it moved that keep pages)
                self._relabel_holds(p, msg["holds"])
        if p.role == P.HOSTD:
            # a host daemon's heartbeat (handle() noted the time): its NUMA node's memory, for the stats
            p.health = {k: msg[k] for k in ("numa_free", "rss") if k in msg}
            self.counters["hostd_heartbeats"] += 1
            return
        if p.instance and int(p.instance["member"]) != 0:
            self.counters["free_from_member"] += 1  # (an instance's free pages: its leader reports them)
            return
        free = {self.lc_of_lg[int(lg)]: float(v) for lg, v in msg["free"].items()}
        short = float(msg.get("shortfall", 0.0))
        if self.cfg.policy.copies:
            # secondary copies: the engine holds their pages (not free for it) while the directory counts them as free
            # space: they count as free, and a claim reclaims them (O(1) each, no copies) before it demotes any main
            # copy
            sec = self.core.secondary_by_pool(p.loc)
            for k in free:
                free[k] += sec.get(k, 0.0)
        if short and self._ctx_hold(p):
            # ctx_hold: the offered units' pages are the rank's to take (its pool thread drops them ahead of the
            # demand, its executor on a deficit): the directory makes room for what they do not cover
            short = max(0.0, short - self.core.offered_bytes(p.loc))
        if self.core.pc.void_pinned_s > 0 and p.role == "gen":
            if short > 0:  # (void_pinned_s: since when it has been short, and by how much now)
                self.short_since[p.loc] = (self.short_since.get(p.loc, (now, 0.0))[0], short)
            else:
                self.short_since.pop(p.loc, None)
        if short:
            # a claim is demand on the FA pool, where the engine allocates prompts: as engine-side bytes there, the
            # directory makes room in the FA pool, not in whichever pool is tightest by fraction (a ctx GPU whose window
            # pool was fuller had its snapshots demoted for an FA claim while the lent FA pages stayed)
            fa = self.lc_of_lg[self.fa_lg]
            free[fa] = free.get(fa, 0.0) - short
            short = 0.0
            self.counters["claims_as_demand"] += 1
        cached = {self.lc_of_lg[int(lg)]: float(v) for lg, v in msg.get("cached", {}).items()}
        self._route(self.core.report_free(p.loc, free, short, now, cached), out)
        ps = msg.get("pool_short")
        if ps and p.role == "ctx":
            # a ctx rank's claim on one pool other than the FA pool (its window pool lacks a chunk's pages while no
            # chunk runs: rank._break_window_wedge): room made there by that pool's own units, whichever pool is the
            # tightest by fraction (an FA claim keeps the FA pool the tightest)
            for lg, nb in ps.items():
                lc = self.lc_of_lg.get(int(lg)) if isinstance(self.lc_of_lg, dict) else self.lc_of_lg[int(lg)]
                if lc is None or float(nb) <= 0:
                    continue
                self.counters["pool_short_claims"] += 1
                self.counters["pool_short_bytes"] += int(nb)
                self._route(self.core.make_room_in(p.loc, lc, float(nb), now), out)
        pc = self.cfg.policy
        if p.d_yield:  # (its hints instead: yieldoffer.py)
            self._yield_offer(p, now, out)
        elif ((p.role == "gen" and (pc.gen_rest_reserve > 0 or pc.gen_offer > 0 or pc.gen_flip_ready))
                or (p.role == "ctx" and p.reclaim and self.ctx_pool and pc.ctx_hold)):
            self._offer(p, now, out)
        if p.role == "ctx" and p.declares(P.CAP_SNAP_OFFER):
            self._snap_offer(p, now, out)

    def _on_config(self, name, msg, now, out):
        """Runtime switches from an operator (A/B arms without a restart): every rank gets them; known keys
        (rank): gen_host_path ("nic" | "fabric"), read_pressure."""
        cfg = {k: v for k, v in msg.items() if k != "t"}
        self.counters["config"] += 1
        for q in self.parts.values():
            out.append((q.name, {"t": P.CONFIG, **cfg}))
        out.append((name, {"t": P.CONFIG, "applied": cfg, "ranks": len(self.parts)}))

    def _free_host(self, lg, gslots):
        gslots = np.asarray(gslots, np.int64)
        if (gslots < 0).any():
            self.counters["host_free_unknown_blocks"] += int((gslots == -1).sum())
            self.counters["host_free_lost_arena"] += int((gslots == LOST_SLOT).sum())  # (_disown)
            gslots = gslots[gslots >= 0]
        if not gslots.size:
            return
        arena, slot = P.split_global_slot(gslots)
        if arena[0] == arena[-1] and (arena == arena[0]).all():  # (one arena: no split by arena)
            ar = self.arenas[int(arena[0])]
            if not ar.owner.lost:
                ar.alloc[lg].release(slot)
            return
        for a in sorted_unique(arena):
            ar = self.arenas[int(a)]
            if ar.owner.lost:
                continue  # (a lost process's arena: its allocator starts afresh when a new process takes it)
            ar.alloc[lg].release(slot[arena == a])

    def _alloc_host(self, node, lg, n, prefer) -> Optional[np.ndarray]:
        """n slots on the node: in one arena if one has them (the preferred owner's first), else spread over the
        node's arenas (a GPU -> host move copies per destination arena): with one arena per move, four arenas each
        ~1,000 slots short of a 2,100-block spill refused it although the node had 4,150 free, and the gen kept the
        chain."""
        ars = [a for a in self.arenas_of_node.get(node, []) if not a.owner.lost]
        if prefer is not None and prefer.declares(P.CAP_OWN_ARENA):
            return self._alloc_own(ars, lg, n, prefer)
        room = room_order(ars, lg)
        order = sorted(ars, key=lambda a: (a.owner is not prefer, room(a)))
        for a in order:
            s = a.alloc[lg].alloc(n)
            if s is not None:
                return P.global_slot(a.idx, s)
        got = self._alloc_spread(ars, lg, n)
        if got is not None:
            self.counters["host_alloc_split"] += 1
        return got

    def _alloc_own(self, ars, lg, n, prefer):
        """n slots for a move out of the GPU of ``prefer`` (CAP_OWN_ARENA) in the arenas it writes: its own and host
        daemons' (device arenas among them), under one_pool any other rank's too (READY "writes_peers": it writes them
        over the NIC). In one arena if one has them (the most room first), else spread over them (_alloc_spread; the
        move then runs one part per arena, spillparts.py): the core plans against the node's room, and one arena per
        move gave up a fifth of the moves into nodes of several arenas. An instance's members all write the same gang
        slots: one arena or None. None if they have fewer in all."""
        one = self.cfg.policy.one_pool
        mine = [a for a in ars if one or a.owner is prefer or a.owner.role == P.HOSTD]
        for a in sorted(mine, key=room_order(ars, lg)):
            s = a.alloc[lg].alloc(n)
            if s is not None:
                return P.global_slot(a.idx, s)
        return None if prefer.instance else self._alloc_spread(mine, lg, n)

    @staticmethod
    def _alloc_spread(ars, lg, n) -> Optional[np.ndarray]:
        """n slots over the arenas ``ars`` (most room first, ``room_order``), None if they have fewer in all."""
        if sum(a.alloc[lg].free for a in ars) < n:
            return None
        parts, left = [], int(n)
        for a in sorted(ars, key=room_order(ars, lg)):
            k = min(left, a.alloc[lg].free)
            if k <= 0:
                continue
            parts.append(P.global_slot(a.idx, a.alloc[lg].alloc(k)))
            left -= k
            if not left:
                break
        return np.concatenate(parts)

    # ------------------------------------------------------------------------------------------ order routing
    def _route(self, items, out):
        """Moves to the source's process (destination slots allocated here), drops to the location's process or,
        for host locations, back to the allocator."""
        if not items:
            return
        per: Dict[str, dict] = {}
        self._route_items(items, per)
        if self._claims_waiting:
            self._waiting_dropped(per, out)  # (claimland.py)
        for name, m in per.items():
            out.append((name, dict(m, t=P.ORDERS)))

    def _route_items(self, items, per):
        # drops and moves out of hosts first: they free host slots the moves into hosts may need
        items = sorted(items, key=lambda it: 0 if type(it).__name__ == "Drop" else
                       1 if type(it).__name__ == "Move" and it.src.kind == "host" else 2)
        for it in items:
            kind = type(it).__name__
            if kind == "Move":
                self._route_move(it, per)
            elif kind == "Drop":
                self._route_drop(it, per)

    def _abort(self, mv, per):
        self._aborted.append(mv.id)
        self._route_items(self.core.abort(mv), per)

    def _route_move(self, mv, per):
        src, dst = mv.src, mv.dst
        if src.kind == "host" and dst.kind == "host":
            self._route_host_move(mv, per)
            return
        if dst.kind == "gpu":
            self._route_pull(mv, per)
            return
        if mv.reason == "stage":
            self._route_stage_push(mv, per)  # (prefix streaming, a push out of a ctx GPU: prefixstream.py)
            return
        sp = self.by_loc[src.id]  # (gpu -> host: host -> host and moves to a GPU were routed above)
        lg = self.fa_lg if mv.kind == "fa" else self.win_lg
        src_slots = self._src_slots(mv)
        if src_slots is None:
            self.counters["move_without_slots"] += 1
            self._abort(mv, per)
            return
        dst_slots = self._alloc_host(dst.node, lg, src_slots.size, prefer=sp)
        if dst_slots is None:
            self._wait_slots(mv, per)
            return
        if sp.instance:
            self._route_member_parts(mv, sp, src_slots, dst_slots, per)
            return
        if (dst_slots.size > 1 and dst_slots[0] >> P.ARENA_SHIFT != dst_slots[-1] >> P.ARENA_SHIFT
                and sp.declares(P.CAP_OWN_ARENA)):  # (spread: _alloc_spread hands out one arena's run after another)
            self._route_arena_parts(mv, sp, lg, src_slots, dst_slots, per)
            return
        self.moves[mv.id] = (mv, dst_slots, sp)
        self._reserve_labels(mv.id, dst_slots)
        self.counters[f"move_{mv.reason}_sent"] += 1
        m = per.setdefault(sp.name, {"moves": [], "drops": []})
        m["moves"].append({"id": mv.id, "kind": mv.kind, "reason": mv.reason, "dst": dst.id,
                           "src_slots": P.pack(src_slots), "dst_slots": P.pack(dst_slots),
                           **self._dst_gens(lg, dst_slots), **self._src_gens(mv, sp)})

    def _wait_slots(self, mv, per, t0=None):
        """A move into a host that has no free slots yet: it waits if a move out of that host is running (its slots
        come back when it ends), else it is given up (two full hosts moving into each other would wait forever)."""
        node = mv.dst.node
        if any(m.src.kind == "host" and m.src.node == node for m, _, _ in self.moves.values()):
            self.counters["move_waits_host_slots"] += 1
            self.slot_waits.append((mv, self._now if t0 is None else t0))
            return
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
            if mv.done:
                continue  # (settled meanwhile: its bytes were lost)
            if self._now - t0 > self.slot_wait_s:
                self.counters["move_no_host_slots"] += 1
                self.counters["move_no_host_slots_timeout"] += 1
                self._abort(mv, per)
                continue
            n = len(self.slot_waits)
            self._route_move(mv, per)
            if len(self.slot_waits) > n:  # still waiting: keep its first try
                self.slot_waits[-1] = (mv, t0)
        for name, m in per.items():
            out.append((name, dict(m, t=P.ORDERS)))

    def _route_pull(self, mv, per):
        """ctx VRAM pool: a unit moves into a ctx GPU (from a host: C2C / fabric / NIC; from a gen GPU: NIC). The
        destination rank lends itself pages outside its reuse tree, copies the bytes in and reports their slots."""
        src, dst = mv.src, mv.dst
        dp = self.by_loc.get(dst.id)
        src_slots = self._src_slots(mv)
        if dp is None or dp.role != "ctx" or src_slots is None:
            self.counters["move_pull_unsupported"] += 1
            self._abort(mv, per)
            return
        granted, ep = self._move_grant(dp, mv, src_slots)
        if not granted:
            self._abort(mv, per)
            return
        self.moves[mv.id] = (mv, None, dp)
        self._epoch_record(("move", mv.id), src.id, src_slots, ep)
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters["move_pull_sent"] += 1
        m = per.setdefault(dp.name, {"moves": [], "drops": []})
        m["moves"].append({"id": mv.id, "kind": mv.kind, "reason": mv.reason, "src": src.id, "dst": dst.id,
                           "op": "pull", "src_slots": P.pack(src_slots), **({"epochs": ep} if ep else {}),
                           **self._read_boots(dp, src.id, src_slots)})

    def _alloc_host_one(self, node, lg, n) -> Optional[np.ndarray]:
        """n slots in one arena of the node (the one with the most room that has them)."""
        ars = self.arenas_of_node.get(node, [])
        for a in sorted(ars, key=room_order(ars, lg)):
            if a.alloc[lg].free >= n and not a.owner.lost:
                s = a.alloc[lg].alloc(n)
                if s is not None:
                    return P.global_slot(a.idx, s)
        return None

    def _route_host_move(self, mv, per):
        """Host -> host over the NIC. The destination slots are in one arena if one has them, else spread over the
        node's arenas (with one arena per move, about a thousand moves an hour were given up although their node had
        room, because no single arena had; chains reach 30k blocks). The destination arena's owner reads (the source may
        span arenas), one read per destination arena, except towards a generation node, where a context process owning
        the whole source writes (to any number of destination arenas)."""
        src, dst = mv.src, mv.dst
        lg = self.fa_lg if mv.kind == "fa" else self.win_lg
        src_slots = self._src_slots(mv)
        if src_slots is None:
            self.counters["move_without_slots"] += 1
            self._abort(mv, per)
            return
        if mv.reason == "stage":  # (prefix streaming: into its request's target arena only, prefixstream.py)
            dst_slots = self._stage_slots(mv, lg, src_slots.size)
        else:
            dst_slots = self._alloc_host_one(dst.node, lg, src_slots.size)
            if dst_slots is None:
                dst_slots = self._alloc_spread([a for a in self.arenas_of_node.get(dst.node, []) if not a.owner.lost],
                                               lg, src_slots.size)
        if dst_slots is None:
            self._wait_slots(mv, per)
            return
        src_a = P.split_global_slot(src_slots)[0]
        src_ar = np.unique(src_a)
        dst_ar = P.split_global_slot(dst_slots)[0]
        src_owner = self.arenas[int(src_ar[0])].owner if src_ar.size == 1 else None
        if dst.node in self.gen_nodes and src_owner is not None and src_owner.role == "ctx" and src_owner.nic:
            op, parts = "write", [(src_owner, np.ones(dst_slots.size, bool))]
        elif dst.passive:
            # host daemons' arenas: their daemons move nothing; each source arena's owner writes its blocks
            op, parts = "write", [(self.arenas[int(a)].owner, src_a == a) for a in src_ar]
        else:
            op, parts = "read", [(self.arenas[int(a)].owner, dst_ar == a) for a in np.unique(dst_ar)]
        if any(ex.role == P.HOSTD for ex, _ in parts):
            # (between two passive hosts the core orders nothing: Location.passive)
            self.counters["move_host_no_mover"] += 1
            self._free_host(lg, dst_slots)
            self._abort(mv, per)
            return
        if not all(ex.nic for ex, _ in parts):
            self.counters["move_host_no_nic"] += 1
            self._free_host(lg, dst_slots)
            self._abort(mv, per)
            return
        grants = [(True, None)] * len(parts)
        if op == "read":
            labels = self._src_labels(mv)
            grants = [self._grant(ex, src.id, src_slots[m], None if labels is None else labels[m]) for ex, m in parts]
            if not all(g for g, _ in grants):
                self._free_host(lg, dst_slots)
                self._abort(mv, per)
                return
        self._reserve_labels(mv.id, dst_slots)
        gens = self._dst_gens(lg, dst_slots)  # (read_at_pick: each part carries its slots')
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters[f"move_host_{op}_sent"] += 1
        # direction by node role (on hardware most host -> host bytes went into the gen hosts, not the ctx hosts)
        roles = ["gen" if n in self.gen_nodes else "ctx" for n in (src.node, dst.node)]
        self.counters[f"move_host_{mv.kind}_bytes_{roles[0]}_to_{roles[1]}"] += (int(src_slots.size)
                                                                                 * self.page_bytes[lg])
        if len(parts) > 1:
            self.counters["move_host_split"] += 1
            self.counters["move_host_split_parts"] += len(parts)
            self.split_moves[mv.id] = {"mv": mv, "dst": dst_slots, "ok": True, "left": set()}
        for (ex, m), (_, ep) in zip(parts, grants):
            if len(parts) > 1:
                pid = next(self._part_ids)
                self.part_of[pid] = mv.id
                self.split_moves[mv.id]["left"].add(pid)
            else:
                pid = mv.id
            self.moves[pid] = (mv, dst_slots[m], ex)
            self._epoch_record(("move", pid), src.id, src_slots[m], ep)
            msg = per.setdefault(ex.name, {"moves": [], "drops": []})
            msg["moves"].append({"id": pid, "kind": mv.kind, "reason": mv.reason, "src": src.id, "dst": dst.id,
                                 "op": op, "src_slots": P.pack(src_slots[m]), "dst_slots": P.pack(dst_slots[m]),
                                 **({"epochs": ep} if ep else {}),
                                 **({"dst_gens": P.pack(self._gens_of(lg, dst_slots[m]), np.uint64)} if gens else {}),
                                 **(self._read_boots(ex, src.id, src_slots[m]) if op == "read" else {})})

    def _route_drop(self, d, per):
        lg = self.fa_lg if d.kind == "fa" else self.win_lg
        if d.loc.kind == "host":
            if d.slots is None:
                self.counters["host_drop_without_slots"] += 1
                return
            self._free_host(lg, self._host_drop_kept(d, lg, per))
            self.counters[f"drop_host_{d.kind}_{d.reason}"] += 1
            return
        p = self.by_loc.get(d.loc.id)
        if p is None:
            return
        if p.lost:
            self.counters[f"drop_gpu_lost_{d.kind}"] += 1  # (its pages went with its process)
            return
        if d.slots is None:
            # a copy the engine never reported (a request's working copy that ended before its prefill report): its
            # pages went with the request
            self.counters[f"gpu_drop_unreported_{d.reason}"] += 1
            return
        sl = np.asarray(d.slots, np.int64)
        if (sl < 0).any():
            # positions a running request has not reported yet: its own pages, freed with it
            self.counters["gpu_drop_unknown_blocks"] += int((sl < 0).sum())
            sl = sl[sl >= 0]
            if not sl.size:
                return
        self.counters[f"drop_gpu_{p.role}_{d.kind}_{d.reason}"] += 1
        if d.kind == "snap" and p.role == "gen" and self._defer_snap_drop(p, sl):
            return  # (an open grant reads that held window: the order goes when it settles, epochs.py)
        m = per.setdefault(p.name, {"moves": [], "drops": []})
        m["drops"].append({"kind": d.kind, "slots": P.pack(sl),
                           **({"invalidate_export": True} if self._drop_invalidates(p, sl) else {})})
