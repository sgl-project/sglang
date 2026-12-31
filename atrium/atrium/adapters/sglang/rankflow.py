# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's events as the service's messages (a mixin of ``rank.SglRank``, pool thread): what the scheduler
thread queued (an admission, a batch taking it, a landing, a prefill, a release, a claim, a request's end), and the
moves the service orders a decode rank to run, with their completions."""

import math
import time

import numpy as np

from atrium.mover.slots import merge_runs
from atrium.service import protocol as P

from .rankstate import reuse_salt
from .localroom import LocalItem
from .settings import DecodeSettings
from .yieldcache import YieldItem


def _prefill_msg(it, tpb) -> dict:
    """PREFILL of a prefill end event (``exec_prefill_end``: request, tokens[, export epoch[, freed hit tokens]])."""
    _, rid, ntok = it[:3]
    k = P.claim_blocks(ntok, tpb)
    msg = {"t": P.PREFILL, "req": rid, "k": k, "fa_slots": P.pack(np.full(k, -1, np.int64))}
    if len(it) > 3 and it[3] is not None:
        msg["read_epoch"] = it[3]
    if len(it) > 4 and it[4]:
        msg["released"] = int(it[4]) // tpb  # (blocks [0, n) SGLang freed: release_at_prefill)
    return msg


class EngineEvents:
    local = None  # local room: the offered pages the keeper drops on its own (localroom.LocalRoom), set before the hello
    clash_trace = None  # ATRIUM_CLASH_TRACE: the keeper's clashtrace.ClashTrace (decode.attach), noted at moves
    moving_pages = 0  # full-attention pages of the demotions in flight (the keeper samples it at a deficit's start)
    #: ATRIUM_D_ROOM_EDGE: [armed, when the last edge FREE was queued, ATRIUM_D_DEFICIT_S] (``room_edge``), else None
    _edge = None
    """Pool thread: one queued engine event at a time, and the moves."""

    def room_edge(self) -> None:
        """ATRIUM_D_ROOM_EDGE (a decode rank of its own location; before the keeper binds ``note_free``): its READY's
        gen_low sets the low watermark, and the keeper's report that crosses below it queues a FREE at once."""
        self._edge = [True, -math.inf, DecodeSettings.read("deficit_s")]
        self.note_free = self._note_free_edge

    def _note_free_edge(self, free_pages: int) -> None:
        """``note_free`` (scheduler thread, every keeper round) with the room edge: below the low watermark an armed
        edge queues one FREE (at most one per ATRIUM_D_DEFICIT_S); at or above it the edge is armed again."""
        self._free_pages = int(free_pages)
        below, e = self._free_pages < self._low_pages, self._edge
        if self._pacer_hold is not None and below != self._pacer_held:  # (as note_free)
            self._pacer_held = below
            self._pacer_hold(below)
        if not below:
            e[0] = True
        elif e[0] and (t := self._clock()) - e[1] >= e[2]:
            e[0], e[1] = False, t
            self._inq.append(("room_edge",))

    def _landed(self, rid: str, ok: bool, members: int, why=None) -> dict:
        """LANDED of this process's part of a plan: a pipeline stage says how many stages report the plan's landing
        (the lease ends once that many came, each counted once by its hello, failed or not)."""
        msg = {"t": P.LANDED, "req": rid, "ok": bool(ok)}
        if why is not None:
            msg["why"] = why
        if self.group:
            msg["members"] = int(members)
        return msg

    def _do(self, it: tuple) -> None:
        kind = it[0]
        if kind == "landing":  # (ref, rid): its LANDED comes from the landing thread, under ref
            entry = ((it[1],) if it[2] == it[1] else (it[1], it[2]), [])
            for key in entry[0]:
                self._land_held[key] = entry
            return
        if self._land_held and kind in ("landed", "prefill", "ctx_free", "release") and it[1] in self._land_held:
            keys, held = self._land_held[it[1]]
            if kind != "landed" or it[1] != keys[0]:
                held.append(it)  # (after its LANDED, as when the scheduler thread reported it)
                return
            for key in keys:
                del self._land_held[key]
            self._do_event(it)
            for ev in held:
                self._do(ev)
            return
        self._do_event(it)

    def _do_event(self, it: tuple) -> None:
        kind = it[0]
        ch = self.ch
        if kind == "admit":
            _, rid, toks, plen, salt = it[:5]
            nb = plen // self.cfg.tpb
            keys = P.chain_keys(toks, self.cfg.tpb, nb, reuse_salt(salt))
            if len(it) > 5:  # (admitted at its pick: a probe now, answered ADVICE; its ADMIT when a batch takes it)
                self._probed[rid] = keys
                ch.send({"t": P.ADMIT, "req": rid, "keys": keys, "probe": True})
                self.counters["probes"] += 1
            else:
                ch.send({"t": P.ADMIT, "req": rid, "keys": keys, "staged": True} if self.staged else
                        {"t": P.ADMIT, "req": rid, "keys": keys})
            self._sent[rid] = (self._clock(), plen)
            self.counters["admits"] += 1
        elif kind == "pick":
            self._admit_at_pick(it[1], it[2])
        elif kind == "pick_unread":
            self._pick_unread(it[1])
        elif kind == "pick_hand":
            self._pick_hand(it[1], it[2])
        elif kind == "pick_drop":
            self._pick_drop(it[1])
        elif kind == "active":
            if it[1] in self._probed:  # (a batch took it with nothing to read: registered, no PLAN)
                self._admit_at_pick(it[1], 0)
            else:
                ch.send({"t": P.ACTIVE, "req": it[1]})
                self.counters["actives"] += 1
        elif kind == "gave_up":
            self.counters["admit_timeouts"] += 1
        elif kind == "landed":
            _, rid, ok = it[:3]
            why = it[3] if len(it) > 3 else None
            if rid in self._advised_read:  # (read from its ADVICE: nothing was leased, nothing to report)
                self._advised_landed(rid, ok, why)
            else:
                ch.send(self._landed(rid, ok, self._planned_n.pop(rid, self.nstages), why))
                self.counters["landed_ok" if ok else "landed_failed"] += 1
            if self.stage > 0:
                self._plans.pop(rid, None)
                self._state.pop(rid, None)
        elif kind == "prefill":
            ch.send(_prefill_msg(it, self.cfg.tpb))
        elif kind == "ctx_free":
            _, rid, relayed = it
            n = self._planned_n.pop(rid, None)
            if n is not None:  # a plan stage 0 never read: its report, now
                # (one its lookup never handed on, voided before it or not scheduled, reached no other stage: no other
                # stage reports it, and a count of every stage would keep its lease past the request's end)
                ch.send(self._landed(rid, True, n if relayed else 1))
                self.counters["plan_unread"] += 1
            if self._pick_refs or self._pick_plans:
                self._pick_unread(rid)
            ch.send({"t": P.CTX_FREE, "req": rid, "expect_gen": True})
            self._forget_ctx(rid)
        elif kind == "release":
            _, rid = it
            self._state.pop(rid, None)
            if self._plans.pop(rid, None) is not None:
                ch.send(self._landed(rid, True, self.nstages))
                self.counters["plan_unread"] += 1
            if self._pick_refs or self._pick_plans:
                self._pick_unread(rid)
            if self.read_at_pick:
                self._advised_release(rid)
        elif kind == "claim":
            _, rid, pg = it[:3]
            msg = {"t": P.CLAIM, "req": rid, "slots": P.pack(pg)}
            if len(it) > 3 and it[3] is not None:
                self._set_live(it[3].mine(), it[3].cid)  # (land lend: not the pages another claim registered)
                if self.claim_ids:
                    msg["cid"], it[3].stamped = it[3].cid, True
            if len(it) > 4:
                msg["read_epoch"] = it[4]
                msg["hold"] = list(it[5])  # (its hold slot: a reader checks it after its data, exportepoch.HoldGens)
            if len(it) > 3 and it[3] is not None and it[3].adopted is not None:  # (land adopt: relabelled at the claim)
                msg["adopted"] = P.pack(it[3].adopted)
                if len(it) > 6 and it[6] is not None:  # (the words those pages keep: the service labels them with these)
                    msg["adopted_tokens"] = P.pack(it[6][it[3].adopted], np.uint64)
            if len(it) > 6 and it[6] is not None and it[3].lent is not None:  # (land lend: registered by another
                msg["lent"] = P.pack(it[3].lent)  # claim, their words are not this claim's token)
                msg["lent_tokens"] = P.pack(it[6][it[3].lent], np.uint64)
            if self.follower:  # (the instance leader claims the instance's whole KV)
                self.counters["member_not_sent_claim"] += 1
                return
            ch.send(msg)
            self.counters["claims"] += 1
            if self.cfg.d_req_log:
                self.say(f"dreq landed rid={rid} pages={len(pg)} t={time.time():.3f}")
        elif kind == "gen_done":
            rid, g = it[1], (it[2] if len(it) > 2 else None)
            if self.follower:
                self.counters["member_not_sent_gen_done"] += 1
            else:
                ch.send({"t": P.GEN_DONE, "req": rid, "cid": g.cid} if g is not None and g.stamped else
                        {"t": P.GEN_DONE, "req": rid})
                self.counters["gen_dones"] += 1
            if self.cfg.d_req_log:
                self.say(f"dreq ended rid={rid} t={time.time():.3f}")
            if g is None:
                g = self._gen.get(rid)
            if g is not None:
                g.done = True
                if g.acked:
                    self._settle_gen(rid, g)
        elif kind == "gen_abandon":
            self.counters["gen_abandoned"] += 1
        elif kind == "lead_quiet":  # (ATRIUM_SGL_P_LEAD_PICK_READ: an early read is quiet)
            self.lead_picks.quiet(*it[1:])
        elif kind == "holds_moved":  # (read_at_pick: the next FREE carries them)
            self._moved_holds.extend(it[1])
        elif kind == "hold_moved":  # (a claim's slot the scheduler thread moved: counted on this thread only)
            self.counters["hold_invalidated_" + it[1]] += 1
        elif kind == "gen_lost":
            rid, pg = it[1], it[2]
            self._set_live(pg, 0)
            if self.follower:
                self.counters["member_not_sent_gen_done"] += 1
                return
            msg = {"t": P.GEN_DONE, "req": rid, "lost": P.pack(pg)}
            if len(it) > 3 and it[3] is not None and it[3].stamped:
                msg["cid"] = it[3].cid
            ch.send(msg)
            self.counters["gen_lost"] += 1
        elif kind == "deficit":
            self._deficit()
        elif kind == "room_edge":  # (ATRIUM_D_ROOM_EDGE: the free pages crossed below the low watermark)
            self.counters["room_edge_frees"] += 1
            self._send_free()
        elif kind == "epoch":
            self._send_free()
        elif kind == "drop_done":
            _, tok, freed = it
            self.counters["drop_pages"] += freed
        elif kind == "local_lost":  # (local room: the keeper dropped offered pages; tombstoned until the answer)
            if self.ready and not self.degraded:
                ch.send({"t": P.GEN_DONE, "lost": P.pack(it[1])})
                t = self._clock()
                ch.send({"t": P.CLOCK, "c0": t, "joined": self.ready})
                self.local.bar.append((t, it[1]))
            else:
                self._orders.append(LocalItem("tomb", it[1]))
        elif kind == "lent_lost":  # (land adopt: pages a landing took over, freed before its claim; as local_lost)
            if self.ready and not self.degraded:
                ch.send({"t": P.GEN_DONE, "req": "", "lost": P.pack(it[1])})  # (main copies: drop_location)
                t = self._clock()
                ch.send({"t": P.CLOCK, "c0": t, "joined": self.ready})
                self.local.bar.append((t, it[1]))
            else:
                self._orders.append(LocalItem("tomb", it[1]))
            self.counters["lent_lost"] += 1
        elif kind == "land_end":  # (land adopt: the scheduler thread took the pages over, or could not)
            self.lander.said_end(it[1], it[2])
        elif kind == "yield_lost":  # (d_yield: the allocator took these pages back; tombstoned until the answer)
            if self.ready and not self.degraded:
                ch.send({"t": P.GEN_DONE, "lost": P.pack(it[1]), **({"holds": it[3]} if it[3] else {})})
                t = self._clock()
                ch.send({"t": P.CLOCK, "c0": t, "joined": self.ready})
                self._ybar.append((t, it[2]))
            else:
                self._orders.append(YieldItem("tomb", it[2]))
        elif kind == "move_go":
            self._start_move(it[1], it[2:])
        elif kind == "move_refused":
            self.ch.send({"t": P.DONE, "id": int(it[1]["id"]), "ok": False})
            self.counters["move_refused"] += 1
        elif kind == "yield_off":  # (d_yield: the keeper let go of the cache; a later READY may have taken it again)
            if not self._yield_want:
                self._yield_gate = False

    def _tier_do(self, it: tuple) -> None:
        kind = it[0]
        if kind == "landing":  # (ref, rid): its LANDED comes from the landing thread, under ref
            entry = ((it[1],) if it[2] == it[1] else (it[1], it[2]), [])
            for key in entry[0]:
                self._land_held[key] = entry
            return
        if (self._land_held and kind in ("landed", "prefill", "ctx_free", "release")
                and it[1] in self._land_held):
            keys, held = self._land_held[it[1]]
            if kind != "landed" or it[1] != keys[0]:
                held.append(it)  # (after its LANDED, as when the scheduler thread reported it)
                return
            for key in keys:
                del self._land_held[key]
            self._do_event(it)
            for ev in held:
                self._do(ev)
            return
        self._do_event(it)


    def _tier_event(self, it: tuple) -> None:
        kind = it[0]
        ch = self.ch
        if kind == "tier_lost_ranges":
            if it[1]:
                pages = np.concatenate([np.arange(a, a + n, dtype=np.int64) for rows in it[1] for a, n in rows])
                ch.send({"t": P.GEN_DONE, "lost": P.pack(pages)})
                self.counters["tier_lost_pages"] += len(pages)
            self.tier_taken = it[2]
        elif kind == "admit":
            _, rid, toks, plen, salt = it
            nb = plen // self.cfg.tpb
            keys = P.chain_keys(toks, self.cfg.tpb, nb, reuse_salt(salt))
            ch.send({"t": P.ADMIT, "req": rid, "keys": keys})
            self._sent[rid] = (self._clock(), plen)
            self.counters["admits"] += 1
        elif kind == "gave_up":
            self.counters["admit_timeouts"] += 1
        elif kind == "landed":
            _, rid, ok = it[:3]
            ch.send(self._landed(rid, ok, self._planned_n.pop(rid, self.nstages), it[3] if len(it) > 3 else None))
            self.counters["landed_ok" if ok else "landed_failed"] += 1
            if self.stage > 0:
                self._plans.pop(rid, None)
                self._state.pop(rid, None)
        elif kind == "prefill":
            ch.send(_prefill_msg(it, self.cfg.tpb))
        elif kind == "ctx_free":
            _, rid, relayed = it
            n = self._planned_n.pop(rid, None)
            if n is not None:  # a plan stage 0 never read: its report, now
                # (one its lookup never handed on, voided before it or not scheduled, reached no other stage: no other
                # stage reports it, and a count of every stage would keep its lease past the request's end)
                ch.send(self._landed(rid, True, n if relayed else 1))
                self.counters["plan_unread"] += 1
            ch.send({"t": P.CTX_FREE, "req": rid, "expect_gen": True})
            self._forget_ctx(rid)
        elif kind == "release":
            _, rid = it
            self._state.pop(rid, None)
            if self._plans.pop(rid, None) is not None:
                ch.send(self._landed(rid, True, self.nstages))
                self.counters["plan_unread"] += 1
        elif kind == "claim":
            _, rid, pg = it[:3]
            msg = {"t": P.CLAIM, "req": rid, "slots": P.pack(pg)}
            if len(it) > 3 and it[3] is not None:
                self._set_live(pg, it[3].cid)
                if self.claim_ids:
                    msg["cid"], it[3].stamped = it[3].cid, True
            if len(it) > 4:
                msg["read_epoch"] = it[4]
                msg["hold"] = list(it[5])  # (its hold slot: a reader checks it after its data, exportepoch.HoldGens)
            if self.follower:  # (the instance leader claims the instance's whole KV)
                self.counters["member_not_sent_claim"] += 1
                return
            ch.send(msg)
            self.counters["claims"] += 1
            if self.cfg.d_req_log:
                self.say(f"dreq landed rid={rid} pages={len(pg)} t={time.time():.3f}")
        elif kind == "gen_done":
            rid, g = it[1], (it[2] if len(it) > 2 else None)
            if self.follower:
                self.counters["member_not_sent_gen_done"] += 1
            else:
                ch.send({"t": P.GEN_DONE, "req": rid, "cid": g.cid} if g is not None and g.stamped else
                        {"t": P.GEN_DONE, "req": rid})
                self.counters["gen_dones"] += 1
            if self.cfg.d_req_log:
                self.say(f"dreq ended rid={rid} t={time.time():.3f}")
            if g is None:
                g = self._gen.get(rid)
            if g is not None:
                g.done = True
                if g.acked:
                    self._settle_gen(rid, g)
        elif kind == "gen_abandon":
            self.counters["gen_abandoned"] += 1
        elif kind == "holds_moved":  # (read_at_pick: the next FREE carries them)
            self._moved_holds.extend(it[1])
        elif kind == "gen_lost":
            rid, pg = it[1], it[2]
            self._set_live(pg, 0)
            if self.follower:
                self.counters["member_not_sent_gen_done"] += 1
                return
            msg = {"t": P.GEN_DONE, "req": rid, "lost": P.pack(pg)}
            if len(it) > 3 and it[3] is not None and it[3].stamped:
                msg["cid"] = it[3].cid
            ch.send(msg)
            self.counters["gen_lost"] += 1
        elif kind == "deficit":
            self._deficit()
        elif kind == "epoch":
            self._send_free()
        elif kind == "drop_done":
            _, tok, freed = it
            self.counters["drop_pages"] += freed
        elif kind == "tier_done":
            _, mid, ok, members, sids, kept, peer, refused = it
            msg = {"t": P.DONE, "id": int(mid), "ok": bool(ok), "members": int(members)}
            if sids is not None:
                msg["slots"] = P.pack(sids)
            if kept:
                msg["kept"] = True
            if refused:
                msg["refused"] = refused
            if peer is not None:
                msg.update(pages=P.pack(peer[0]), hold=list(peer[1]), read_epoch=peer[2])
            ch.send(msg)
            self.counters["tier_dones"] += 1
        elif kind == "tier_lost":  # (the server's own LRU drops: as a decode rank's local drops, no request)
            ch.send({"t": P.GEN_DONE, "lost": P.pack(it[1])})
            self.counters["tier_lost_pages"] += len(it[1])
        elif kind == "tier_labels":
            ch.send({"t": P.TIER_LABELS, "labels": it[1], "read_epoch": it[2]})
            self.counters["tier_labels_sent"] += len(it[1])
        elif kind == "tier_reparked":
            _, rid, key, rows, pages, hold, members, epoch = it
            msg = {"t": P.TIER_REPARKED, "req": rid, "key": int(key), "rows": [list(map(int, r)) for r in rows],
                   "pages": P.pack(pages), "members": int(members)}
            if hold is not None:
                msg.update(hold=list(hold), read_epoch=epoch)
            ch.send(msg)
            self.counters["tier_reparked_sent"] += 1
        elif kind == "tier_landing":
            ch.send({"t": P.TIER_LANDING, "r": it[1].tolist()})
            self.counters["tier_landings_sent"] += 1
        elif kind == "tier_fenced":
            ch.send({"t": P.TIER_FENCED, "end": it[1]})

    def _deficit(self) -> None:
        """A deficit goes out at once in a FREE. With d_yield engaged it is only counted: SGLang's budget already counts
        every resting page the engine takes back itself, so the service has no room to make beyond them."""
        if self.yields is not None and self.yields.engaged:
            self._shortfall = 0
            self.counters["shortfalls"] += 1
            return
        self._send_free()

    def _forget_ctx(self, rid: str) -> None:
        self._sent.pop(rid, None)
        self._state.pop(rid, None)
        self._plans.pop(rid, None)
        self._t_admit.pop(rid, None)
        self._planned_n.pop(rid, None)
        self._open.pop(rid, None)
        self._waiting.discard(rid)  # (released before a batch took it: no ACTIVE)
        self._advice.pop(rid, None)
        self._probed.pop(rid, None)
        self._advised.pop(rid, None)
        self._advised_bound.pop(rid, None)
        self._pick_v.pop(rid, None)
        self._advised_read.discard(rid)

    def _admit_at_pick(self, rid: str, n: int) -> None:
        """Stage 0: the ADMIT of request ``rid`` once a batch took it, reading blocks [0, ``n``) (0: none, no PLAN
        answers it); its PLAN goes to every stage (``wait_pick``)."""
        keys = self._probed.pop(rid, None)
        if keys is None:  # (released, or not probed: nothing to admit)
            self.counters["pick_unprobed"] += 1
            return
        msg = {"t": P.ADMIT, "req": rid, "keys": keys, "at_pick": int(n)}
        self._echo_v(rid, msg)
        self.ch.send(msg)
        self.counters["pick_admits" if n else "pick_admits_none"] += 1
        if n and not self.read_at_pick:  # (read_at_pick: no PLAN answers it)
            self._sent[rid] = (self._clock(), 0)

    def _pick_unread(self, ref: str) -> None:
        """Request ``ref``'s PLAN at its pick is not read here (released, or its load cancelled, before a load took
        it): reported as done with, unread, now or, picked here, when it comes (``_pick_plan``)."""
        with self._pick_cv:
            there, picked = ref in self._pick_plans, ref in self._pick_refs
            self._pick_refs.discard(ref)
            plan = self._pick_plans.pop(ref, None)
            if picked and not there:
                self._gone(ref, True)
        if plan is not None:
            self.ch.send(self._landed(ref, True, self.nstages))
            self.counters["pick_unread"] += 1

    # ------------------------------------------------------------------ moves
    def _start_move(self, mv: dict, gated=None) -> None:
        """A move the service orders: a decode rank copies its HBM pages into a host arena (its own with the copy
        engine, a host daemon's over the NIC). A prefill server only reads: it refuses every move, as a rank without a
        mover, a degraded one (its pages were let go) and a host -> host move (it writes no other rank's arena) do.
        With d_yield a demotion of full-attention pages starts once the keeper let it (``gated``: its source pages and
        the reclaims before; one that starts ungated, the cache not engaged, takes the count now): a reclaim of one of
        its pages after that makes it report failed (``_yield_moved``)."""
        mid = int(mv["id"])
        if self.mover is None or self.degraded or self.role == "ctx" or mv.get("op") in ("pull", "read", "write"):
            self.ch.send({"t": P.DONE, "id": mid, "ok": False})
            self.counters["move_refused"] += 1
            return
        fa = self.yields is not None and not (self.cfg.groups and mv.get("kind") == "snap")
        if fa and gated is None and self._yield_gate:
            self._orders.append(YieldItem("move", (mv, P.unpack(mv["src_slots"]))))
            return
        tok = self._token()
        if fa:
            self._ysrc[tok] = gated or (P.unpack(mv["src_slots"]), self.yields.seq)
        try:
            # everything that can fail before the mover owns the transfers: a failure here sends the terminal DONE,
            # as nothing was posted (the mover raises before it posts; a failed post it reports at poll)
            src, dst = P.unpack(mv["src_slots"]), P.unpack(mv["dst_slots"])
            # how scattered the copies are: a run of pages consecutive on both sides is one range per buffer
            # (an arena that mirrors its slots joins pages against descending slots: the second count)
            runs = int(merge_runs(dst, src)[2].size)
            runs_mirror = int(merge_runs(-np.asarray(dst, np.int64), src)[2].size)
            self._moves[tok] = (mid, self.boot)
            if len(dst):
                self._move_dst[tok] = int(dst[0]) >> P.ARENA_SHIFT
            kw = {"epochs": mv["epochs"]} if mv.get("epochs") else {}
            if mv.get("dst_gens") is not None:  # (read_at_pick: the slots' new generations, slotgens.py)
                kw["gens"] = P.unpack(mv["dst_gens"], np.uint64)
            if self.cfg.groups and mv.get("kind") == "snap":  # (window page ids and slots: the window group's)
                kw["lg"] = 1
            self.mover.demote(src, dst, tok, **kw)
        except Exception as e:
            self._moves.pop(tok, None)
            self._move_dst.pop(tok, None)
            if self._ysrc:
                self._yield_moved(tok)
            self.ch.send({"t": P.DONE, "id": mid, "ok": False})
            self.counters["move_errors"] += 1
            if self.counters["move_errors"] <= 5:
                self.say(f"move {mid} failed to start: {e}")
            return
        if self.local is not None and self.local.torn(src):  # (registered first: a page dropped before reads garbage)
            self.local.void.add(tok)
        if self.clash_trace is not None:
            self.clash_trace.demote(tok, src, mid)
        self.counters["moves_started"] += 1
        self.counters["move_pages"] += len(src)
        self._moving[tok] = n = 0 if kw.get("lg") else len(src)
        if mv.get("src_gens") is not None:
            self._src_gens[tok] = (src, P.unpack(mv["src_gens"], np.uint64))
        elif not kw.get("lg"):
            self.counters["moves_unchecked"] += 1
        self.moving_pages += n
        self.counters["move_runs"] += runs
        self.counters["move_runs_mirror"] += runs_mirror

    def _tier_start_move(self, mv: dict) -> None:
        """A move the service orders: a decode rank copies its HBM pages into a host arena (its own with the copy
        engine, a host daemon's over the NIC). A prefill server only reads: it refuses every move, as a rank without a
        mover, a degraded one (its pages were let go) and a host -> host move (it writes no other rank's arena) do;
        with the HBM tier it takes a pull or a fetch, for stage 0's next safe point (ptier.py)."""
        mid = int(mv["id"])
        tier = self.tier_in is not None and self.mover is not None and not self.degraded
        if "sids" in mv:  # (a pull into a landing this process can no longer take: rankmsgs.py hands it to tier_order)
            self.ch.send({"t": P.DONE, "id": mid, "ok": False, "members": self.nstages})
            self.counters["move_refused"] += 1
            return
        if tier and mv.get("op") in ("pull", "fetch"):
            self.tier_in.append(("pull", mv))
            self.counters["tier_pull_orders"] += 1
            return
        if self.mover is None or self.degraded or self.role == "ctx" or mv.get("op") in ("pull", "read", "write"):
            self.ch.send({"t": P.DONE, "id": mid, "ok": False})
            self.counters["move_refused"] += 1
            return
        tok = self._token()
        try:
            # everything that can fail before the mover owns the transfers: a failure here sends the terminal DONE,
            # as nothing was posted (the mover raises before it posts; a failed post it reports at poll)
            src, dst = P.unpack(mv["src_slots"]), P.unpack(mv["dst_slots"])
            # how scattered the copies are: a run of pages consecutive on both sides is one range per buffer
            # (an arena that mirrors its slots joins pages against descending slots: the second count)
            runs = int(merge_runs(dst, src)[2].size)
            runs_mirror = int(merge_runs(-np.asarray(dst, np.int64), src)[2].size)
            self._moves[tok] = (mid, self.boot)
            if len(dst):
                self._move_dst[tok] = int(dst[0]) >> P.ARENA_SHIFT
            kw = {"epochs": mv["epochs"]} if mv.get("epochs") else {}
            if mv.get("dst_gens") is not None:  # (read_at_pick: the slots' new generations, slotgens.py)
                kw["gens"] = P.unpack(mv["dst_gens"], np.uint64)
            if self.cfg.groups and mv.get("kind") == "snap":  # (window page ids and slots: the window group's)
                kw["lg"] = 1
            self.mover.demote(src, dst, tok, **kw)
        except Exception as e:
            self._moves.pop(tok, None)
            self._move_dst.pop(tok, None)
            self.ch.send({"t": P.DONE, "id": mid, "ok": False})
            self.counters["move_errors"] += 1
            if self.counters["move_errors"] <= 5:
                self.say(f"move {mid} failed to start: {e}")
            return
        self.counters["moves_started"] += 1
        self.counters["move_pages"] += len(src)
        self._moving[tok] = n = 0 if kw.get("lg") else len(src)
        if mv.get("src_gens") is not None:
            self._src_gens[tok] = (src, P.unpack(mv["src_gens"], np.uint64))
        elif not kw.get("lg"):
            self.counters["moves_unchecked"] += 1
        self.moving_pages += n
        self.counters["move_runs"] += runs
        self.counters["move_runs_mirror"] += runs_mirror

    def _move_done(self, tok, ok, nbytes, t0, t1) -> None:
        """A demotion's report (``SglMover.poll``): ok or not; "hung" (given up while its transfers run: the move
        fails, its destination stays reserved), then "ended" (they ended: the destination is free). A move in flight
        when the rank degraded (``_carried``) is said only to have ended, once its transfers did (ok or not, or
        "ended" after "hung"), as the process that received it (CAP_MOVES_SURVIVE, ``_say_ended``)."""
        self.moving_pages -= self._moving.pop(tok, 0)  # (its report: ok, failed or hung)
        if self.clash_trace is not None:
            self.clash_trace.demote_end(tok, ok, self.local is not None and tok in self.local.void)
        aborted = self.yields is not None and ok != "hung" and self._yield_moved(tok)
        stale = self._stale_src(tok) if ok != "hung" and tok in self._src_gens else ()
        if self.local is not None and ok != "hung" and tok in self.local.void:  # (local room: a source page went first)
            self.local.void.discard(tok)
            aborted = True
        if tok in self._carried:
            if ok != "hung":  # ("hung": its transfers still run)
                self._move_dst.pop(tok, None)
                self.counters["moves_carried_ended"] += 1
                self._say_ended(tok, *self._carried.pop(tok))
            return
        if ok == "hung":
            ent = self._moves.pop(tok, None)
            if ent is None:
                return
            self._hung_moves[tok] = ent
            self._move_dst.pop(tok, None)
            self.ch.send({"t": P.DONE, "id": ent[0], "ok": False, "hung": True})
            self.counters["moves_hung"] += 1
            if self.counters["moves_hung"] <= 5:
                self.say(f"move {ent[0]} given up while its transfers run: its destination is kept until they end")
            return
        if ok == "ended":
            if tok in self._hung_moves:
                self.counters["moves_hung_ended"] += 1
                self._say_ended(tok, *self._hung_moves.pop(tok))
            return
        ent = self._moves.pop(tok, None)
        if ent is None:
            return
        if aborted:  # (d_yield: a reclaim took a page it read: its copy may be torn, never published)
            ok = False
            self.counters["yield_moves_aborted"] += 1
        if len(stale):
            ok = False
            self.counters["move_stale_source_pages"] += len(stale)
        # (kept as the hung ones' ends are: a service that has lost this process drops it, and the READY after the
        # hello again has it said as "ended", which frees the destination that service kept)
        self._ended[tok] = (*ent, self._clock())
        self.ch.send({"t": P.DONE, "id": ent[0], "ok": bool(ok), **({"stale": P.pack(stale)} if len(stale) else {})})
        self.counters["moves_ok" if ok else "moves_failed"] += 1
        self.counters["move_bytes"] += int(nbytes)
        self.dst_bytes[self._move_dst.pop(tok, -1)] += int(nbytes)

    def _stale_src(self, tok) -> np.ndarray:
        """The demotion's post-read check, as every other read's: the source pages of ``tok``, whose copy ended, that do
        not hold the token the directory lists its blocks under (freed, or another claim's: the bytes are not theirs)."""
        src, gens = self._src_gens.pop(tok)
        return src[self.epoch.pages.memory[src] != gens]

    def _yield_moved(self, tok) -> bool:
        """d_yield: the demotion ``tok`` ended; whether a reclaim took a page it reads since it was let start (the
        reclaim marks them before it frees them, and this runs after the mover saw the transfers end)."""
        ent = self._ysrc.pop(tok, None)
        return ent is not None and bool((self.yields.taken[ent[0]] > ent[1]).any())

    def _pick_hand(self, ref, hand) -> None:
        """Native posting: the pool owns the handoff and delivers a PLAN already here or one that comes later."""
        self._pick_refs.discard(ref)
        if self.read_at_pick:  # (its reads are its ADVICE's: no PLAN comes)
            self._advised_hand(ref, hand)
        elif self.degraded or ref in self._pick_plans:
            hand(self._pick_plans.pop(ref, None))
        else:
            self._pick_hands[ref] = hand

    def _pick_drop(self, ref) -> None:
        """A native batch ended without reading this pick: forget its callback and discard a future PLAN (read_at_pick:
        an ADVICE of it that came after its handoff)."""
        if self.read_at_pick:
            self._pick_refs.discard(ref)
            self._advised.pop(ref, None)
            return
        pending = self._pick_hands.pop(ref, None) is not None or ref in self._pick_refs
        self._pick_refs.discard(ref)
        if ref in self._pick_plans:
            self._pick_plans.pop(ref)
        elif pending and not self.degraded:
            self._gone(ref, False)

    def carrying(self) -> list:
        """The moves whose transfers still run, [move id, the boot of the process that received it]: every hello
        after a degrade lists them ("carrying"); the service keeps their destinations until their end, and gives back
        at once what it kept for this writer and is not listed (CAP_MOVES_SURVIVE)."""
        return sorted([m, b] for m, b in (*self._hung_moves.values(), *self._carried.values()))

    def _say_ended(self, tok, mid: int, boot: str) -> None:
        """DONE "ended" for move ``mid`` (its transfers' token ``tok``) as the process ``boot`` that received it; kept (``_ended``) until a service
        that knows this process is known to have read it (``_m_clock``), and said again after every new READY until
        then: one said while the service counted this process lost (it answers RESET and drops it) is not lost,
        whatever the order of the loss, the end and the degrade. A service that already had it counts the repeat
        (done_unknown)."""
        self._ended[tok] = (mid, boot, self._clock())
        self.ch.send({"t": P.DONE, "id": mid, "ok": False, "ended": True, "boot": boot})
