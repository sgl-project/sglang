# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode rank's landing of a request's hit prefix from its source (``ATRIUM_SGL_HIT_PREFIX``).

The prefill server frees a request's hit pages [0, K) right after its forward and sends only [K, L); the decode rank
reads [0, K) at its pick from where the directory holds them. SGLang calls the lander on its scheduler thread
(``DecodePreallocQueue.attach_hit_prefix_lander``), and no call waits:

- ``start(req, k_tokens, page_ids)`` once the request was picked and its destination published: the pool thread sends
  GEN_ADMIT (the grant is made then, never earlier) and, at its GEN_PLAN, reads every range of the plan's main copies
  (rung 2) into ``page_ids``: from this rank's own pool or own host arena with the copy engine (the demotions' paced
  copies, under their rate ``ATRIUM_SGL_HOST_COPY_GBS``, a landing's ahead of the demotions: a running one stops for
  it after its slice while the pool's free pages are at or above its low watermark, READY ``gen_low``), from another
  decode rank or a host arena with one NIXL READ per remote process, a P-tier copy (READY ``gen_land_tier``) with one
  per prefill member, of its own layers, under its word and hold slots. A running request's pages, and a d_yield rank's
  resting pages (its allocator may take them back during the copy, their hold moved first), here or on another decode
  rank, are read under their hold (the load's ``epochs``), checked once the reads ended: this rank's own in its
  memory, another's over the NIC; with page tokens (``page_tokens``, ATRIUM_D_LAND_ADOPT: the load's ``gens``) under
  the owner's word and each page's word instead (exportepoch.PageWords: it moves only with the page's bytes);
- ``poll(rid)``: 0 while the landing runs; 1 once every read completed (LANDED rung 2 was sent before); 2 when it
  failed (no rung-2 plan, a plan short of K or naming a prefill server's pages other than a P-tier copy it reads, a
  read or an epoch check that failed, its deadline: LANDED rung 4, which settles the grant at once; SGLang recomputes
  the request under a new bootstrap room, so a new request id, keeping its prefix);
- ``cancel(rid)``: True once no read can still write the request's pages, never before. A landing cancelled before it
  ended ends with LANDED rung 4 "cancelled" (SGLang may then start the same request again: a rebind).

With ``ATRIUM_D_YIELD_READ_END`` (its d_yield cache's ``read_end``) a read of this rank's own pool is in flight on the
rank itself: its source pages are queued for the keeper's safe point as it is posted (YieldItem "read") and again at the
landing's end (``_end``: "unread"), so an admission waits for them while the copy runs and no longer once it ended,
without the service (which leaves that read out of the class it hints: core yield_grant_read ``own``).

Each GEN_ADMIT is answered by exactly one GEN_PLAN, in order (``_on_gen_admit``), and the plan names only the request:
the GEN_ADMITs of a request wait for their plans in one queue, and a landing that ended before its plan came stays
there until that plan comes, so a later landing of the request never takes it. A landing's deadline is its grant's
(READY ``gen_land_deadline_s`` from its GEN_ADMIT, which the service receives later; ``move_deadline_s`` from its
reads when the policy sets it): past it the landing fails at once, and its pages stay out of SGLang's hands until its
reads ended (``HELD_S`` later still held: counted ``land_held_past_deadline`` and said once). A rank that lost the
service (a new boot) forgets the landings it waits plans for. Every GEN_ADMIT is answered by exactly one LANDED,
always with a rung, while the rank keeps its boot."""
import collections
from typing import Dict, List

import numpy as np

from atrium.mover.slots import extents
from atrium.service import protocol as P

from . import caps as C
from .loads import ARENA_SHIFT
from .rankstate import Source, request_ref
from .settings import PrefillSettings
from .yieldcache import YieldItem

PENDING, LANDED, FAILED = 0, 1, 2

#: seconds past its deadline a landing's reads may still hold its pages before it is counted and said
HELD_S = 10.0


class Landing:
    """One request's landing. The pool thread owns it but for ``cancelled``, which the scheduler thread sets; it sets
    ``quiet`` (nothing writes its pages) before ``state`` (``poll``'s answer), each once it holds."""

    __slots__ = ("rid", "ref", "k", "pages", "t0", "deadline", "boot", "state", "quiet", "ended", "cancelled", "jobs",
                 "handles", "epochs", "nbytes", "why", "held", "own", "check", "row", "adopt", "adopting")

    def __init__(self, rid, ref: str, k: int, pages: np.ndarray):
        self.rid, self.ref, self.k, self.pages = rid, ref, k, pages
        self.t0 = self.deadline = 0.0
        self.boot, self.state, self.quiet, self.ended, self.cancelled, self.why = None, PENDING, True, False, False, None
        self.held = False  # (counted past its deadline + HELD_S)
        self.jobs, self.handles, self.epochs = [], [], ()
        self.nbytes = collections.Counter()
        self.own = None  # (read_end: the own pool's pages its reads posted, in flight on this rank until its end)
        self.check = None  # (ATRIUM_SGL_CHECKSUM_D: landcheck.LandCheck.begun's)
        #: ATRIUM_D_LAND_ADOPT: its row, its own pool's held pages to take over [(a, b, pages, fresh, holds)], and set
        #: (pool thread) once its reads ended and only the take-over is left, the scheduler thread's at its poll
        self.row, self.adopt, self.adopting = None, [], False


class Lander:
    def __init__(self, rank):
        self.rank = rank
        self.recs: Dict[object, Landing] = {}  # scheduler thread: rid -> its landing, until poll or cancel ends it
        self._new: collections.deque = collections.deque()  # scheduler -> pool thread: landings started
        self._cancels: collections.deque = collections.deque()  # scheduler -> pool thread: landings cancelled
        self._waiting: Dict[str, collections.deque] = {}  # pool thread: request -> its landings in GEN_ADMIT order
        self._active: List[Landing] = []  # pool thread: landings whose reads were posted, until they ended
        self._boot = rank.boot
        self._orphaned = False  # the pool thread is gone: the scheduler thread ends what remains (``cancel``)
        #: pool thread: a landing's bound from its GEN_ADMIT, its grant's (READY gen_land_deadline_s: the service opens
        #: the grant on receipt, so this one ends first)
        self.grant_s = float("inf")
        self.tier_reads = False  # (READY gen_land_tier: a P-tier copy is read from every prefill member)
        self.tier_sid = False  # (READY tier_sid_words: each page it reads there checked by its SID's word)
        self.check = None  # ATRIUM_SGL_CHECKSUM_D: the landings' digests (landcheck.LandCheck)
        self.keeper = None  # ATRIUM_D_LAND_ADOPT: the keeper whose held pages a landing takes over (decode.attach)
        self._fallback_said: set = set()  # (pool thread) causes of an own-pool copy said once
        #: (pool thread, ATRIUM_D_LAND_ADOPT) per page of this rank's pool: a landing's plan will take it over, from
        #: that plan to the landing's end; another landing's plan copies it instead of failing at its own take-over
        self._adopting = None

    @property
    def busy(self) -> bool:
        return bool(self._new or self._cancels or self._waiting or self._active)

    # ------------------------------------------------------------------ the scheduler thread
    def start(self, req, k_tokens: int, page_ids) -> None:
        tpb = self.rank.cfg.tpb
        rec = Landing(req.rid, request_ref(req), int(k_tokens) // tpb, np.array(page_ids, np.int64, copy=True))
        self.recs[rec.rid] = rec
        if self.keeper is not None:
            rec.row = req.kv.req_pool_idx
        if self.check is not None and rec.k > 0:
            rec.check = self.check.begun(req, rec.k)
        if rec.k <= 0 or rec.k * tpb != int(k_tokens) or rec.pages.size != rec.k or self._orphaned:
            self.rank.counters["land_fail_args" if not self._orphaned else "land_fail_orphaned"] += 1
            rec.state = FAILED  # (no GEN_ADMIT: nothing to answer)
            return
        self._new.append(rec)
        self._wake()

    def poll(self, rid) -> int:
        rec = self.recs.get(rid)
        if rec is None:
            return FAILED
        if rec.adopting and not self._orphaned:
            self._take_over(rec)
        st = FAILED if self._orphaned and rec.state == PENDING else rec.state
        if st != PENDING and rec.quiet:
            del self.recs[rid]
        return st

    def cancel(self, rid) -> bool:
        rec = self.recs.get(rid)
        if rec is None:
            return True
        if self._orphaned:
            self._reap(rec)
        if rec.adopting:  # (its reads ended: nothing was taken over, its row keeps the pages SGLang gave it)
            rec.adopting, rec.state = False, FAILED
            self.rank._inq.append(("land_end", rec, "cancelled"))
            self._wake()
        if rec.quiet and (rec.state != PENDING or self._orphaned):
            del self.recs[rid]
            return True
        if not rec.cancelled:
            rec.cancelled = True
            self._cancels.append(rec)
            self._wake()
        return False

    def _wake(self) -> None:
        if self.rank.ch is not None:
            self.rank.ch.wake()

    def _take_over(self, rec: Landing) -> None:
        """(scheduler thread, ATRIUM_D_LAND_ADOPT) The landing's reads ended: its row maps the held pages of this
        rank's pool its plan named, which leave their holds (no byte moves), and the pages SGLang gave it for them go
        back. Pages no longer held by the holds the plan found (nor lent under them: ATRIUM_D_LAND_LEND) fail the
        landing (rung 4); with page words, pages held or lent whose word moved since the plan (their bytes may have):
        a page a hold keeps again under another hold, its bytes unchanged, passes. The pool thread says it."""
        rec.adopting = False
        k, rank, why = self.keeper, self.rank, None
        src = np.concatenate([x[2] for x in rec.adopt])
        if rec.boot != rank.boot or rank.degraded:
            why = "service_lost"
        elif not k.lendable(src, np.concatenate([x[4] for x in rec.adopt]),
                            None if rec.adopt[0][5] is None else np.concatenate([x[5] for x in rec.adopt])):
            why = "adopt_moved"
        else:
            k.pool.write_row(rec.row, [(a, sl) for a, _, sl, *_ in rec.adopt])
            pos = np.concatenate([np.arange(a, b) for a, b, *_ in rec.adopt])
            lent = k.lend(src, (rec.ref, rec.row), pos, rec.pages.copy())
            if lent:  # (ATRIUM_D_LAND_LEND: pages other rows map, lent to this one too)
                rec.nbytes["land_bytes_lent"] += lent * rank.cfg.page_bytes
            k._free(np.concatenate([x[3] for x in rec.adopt]), exported=False, check_writes=False, path="adopt_swap")
        if why is not None and rec.check is not None:  # (its digest may be of pages reused since: the readout skips it)
            self.check.void(rec.rid, why)
        rec.state = LANDED if why is None else FAILED
        rank._inq.append(("land_end", rec, why))
        self._wake()

    def _reap(self, rec: Landing) -> None:
        """(scheduler thread, the pool thread gone) ``rec`` is quiet once every read it posted ended."""
        nic = self.rank.mover.nic
        while rec.handles and nic.state(rec.handles[-1]) != "PROC":  # (releases an ended handle: asked once)
            rec.handles.pop()
        if not rec.handles and all(j.done() and (j.error is None or j.quiet) for j in rec.jobs):
            rec.quiet = True

    # ------------------------------------------------------------------ the pool thread
    def step(self) -> None:
        """One round: GEN_ADMIT of the landings started, the end of those cancelled or timed out before their plan
        came, and of those whose reads ended or whose deadline passed."""
        if self.rank.boot != self._boot:  # (the service forgot this rank's landings: no plan comes for them)
            self._boot = self.rank.boot
            for rec in [x for q in self._waiting.values() for x in q if not x.ended]:
                self._end(rec, "plan", said=False)
            self._waiting.clear()
        while self._new:
            self._admit(self._new.popleft())
        while self._cancels:
            rec = self._cancels.popleft()
            if not rec.ended and rec.quiet:  # (waiting for its plan: it stays queued for that plan)
                self._end(rec, "cancelled")
        if self._waiting:
            late = self.rank._clock() - self.rank.cfg.admit_timeout_s
            for rec in [x for q in self._waiting.values() for x in q if not x.ended and x.t0 < late]:
                self._end(rec, "plan")
        if self._active:
            self._active = [rec for rec in self._active if not self._settled(rec)]

    def abandon(self) -> None:
        """(the pool thread, as it stops) The scheduler thread ends every landing left: ``cancel`` answers True once
        its reads ended, ``poll`` 2."""
        self._orphaned = True

    def _admit(self, rec: Landing) -> None:
        rank = self.rank
        if rec.cancelled or not rank.ready or rank.degraded:
            self._end(rec, "cancelled" if rec.cancelled else "plan", said=False)  # (no GEN_ADMIT: no LANDED)
            return
        rank.ch.send({"t": P.GEN_ADMIT, "req": rec.ref, "k": rec.k, "released": True})
        rank.counters["land_started"] += 1
        rec.t0, rec.boot = rank._clock(), rank.boot
        rec.deadline = rec.t0 + self.grant_s
        self._waiting.setdefault(rec.ref, collections.deque()).append(rec)

    def on_plan(self, m: dict) -> None:
        """GEN_PLAN: the oldest GEN_ADMIT of its request waiting is its; a landing still on it posts its reads."""
        q = self._waiting.get(m["req"])
        if not q:
            self.rank.counters["gen_plan_unexpected"] += 1
            return
        rec = q.popleft()
        if not q:
            del self._waiting[m["req"]]
        if rec.ended:
            self.rank.counters["gen_plan_after_end"] += 1  # (its landing was cancelled or timed out first)
            return
        if rec.cancelled:
            self._end(rec, "cancelled")
            return
        loads = next((s["loads"] for s in m.get("sources", ()) if int(s["rung"]) == 2), None)
        if int(m.get("k", 0)) < rec.k or not loads:
            self._end(rec, "plan")
            return
        if any(self.rank.locs.get(int(x["src"]), {}).get("role") == "ctx" and self._tier_keys(x) is None
               for x in loads):
            self._end(rec, "ctx_source")  # (a prefill server's pages: read from here only as a P-tier copy)
            return
        rec.quiet = False  # (before the first read)
        move_s = self.rank.mover.move_deadline_s
        if move_s > 0:
            rec.deadline = min(rec.deadline, self.rank._clock() + move_s)
        try:
            self._post(rec, loads)
        except Exception as e:  # noqa: BLE001 - this landing fails once what it posted ended
            rec.why = "read"
            self.rank.say(f"hit prefix {rec.ref}: read not posted: {type(e).__name__}: {e}")
        self._active.append(rec)

    def _post(self, rec: Landing, loads: list) -> None:
        rank, mover = self.rank, self.rank.mover
        st = mover.stores()
        for x in loads:
            a, b = int(x["a"]), min(int(x["b"]), rec.k)
            if a >= b:
                continue
            if rec.check is not None:
                rec.check[3].append((int(x["src"]), a, b))
            if "members" in x:
                self._post_members(rec, x, a, b)
                continue
            lid, sl, dst = int(x["src"]), P.unpack(x["slots"])[:b - a].astype(np.int64), rec.pages[a:b]
            if mover.epoch is not None and x.get("epochs"):  # (checked once the reads ended, as a prefill stage's)
                # (page tokens: the word of each page it reads, checked against its token; 0, not checked)
                tok = {"pages": sl, "tokens": P.unpack(x["gens"], np.uint64)[:b - a]} if "gens" in x else {}
                rec.epochs += tuple((o, {**label, "read_a": a, "read_b": b, **tok}) for o, label in x["epochs"].items())
            if lid == rank.loc:  # this rank's own pool: its held pages taken over (land adopt), else a copy on its GPU
                if self.keeper is not None:
                    m = self._adoptable(rec, a, b, sl, dst)
                    if m == b - a:
                        continue
                    sl, dst = sl[m:], dst[m:]
                self._copy(rec, "land_bytes_own_hbm", extents(st["hbm"], {0: dst}, st["hbm"], {0: sl}))
                if rank.yields is not None and rank.yields.read_end:
                    rank._orders.append(YieldItem("read", sl))
                    rec.own = sl if rec.own is None else np.concatenate([rec.own, sl])
                continue
            host = lid in rank.host_locs
            if host and mover.own_arena is not None:  # this rank's own host arena: a copy over C2C
                own = (sl >> ARENA_SHIFT) == mover.own_arena
                if own.any():
                    self._copy(rec, "land_bytes_own_arena",
                               extents(st["hbm"], {0: dst[own]}, st["host"], {0: mover.own_slots(sl[own])}))
                    sl, dst = sl[~own], dst[~own]
            if not sl.size:
                continue
            src = Source("host" if host else "gpu", lid, None if host else rank.locs[lid]["name"], a, b, sl,
                         owner_boots=x.get("boots"))
            for read in mover.prepare(src, dst):
                h, n = mover.post_read(read)
                rec.handles.append(h)
                rec.nbytes["land_bytes_remote"] += n

    def _adoptable(self, rec: Landing, a: int, b: int, sl: np.ndarray, dst: np.ndarray) -> int:
        """(ATRIUM_D_LAND_ADOPT) How many leading pages of ``sl`` (this rank's pool) the row maps at the landing's end
        with no copy: all when all are held (the keeper's map, read here and checked again where they are taken over),
        else none; they are copied, counted ``land_adopt_fallback_<why>`` and said once per cause: "running" (a
        running request's pages, or a finished one's not yet held) or "partial" (some held, some not). With
        ATRIUM_D_LAND_LEND a page other rows map counts as held (lent again), and of a piece whose leading pages are
        held only the rest is copied (``land_tail_copies``, ``land_tail_copied_bytes``)."""
        lends, n = self.keeper.lends, b - a
        hids = self.keeper.owner[sl]
        if lends is not None:
            hids = lends.hids(sl, hids)
        held = hids >= 0
        m = n if held.all() else int(np.argmin(held)) if lends is not None else 0
        if lends is None and self._adopting is None:
            self._adopting = np.zeros(len(self.keeper.owner), bool)
        taken = lends is None and m and self._adopting[sl].any()
        if m and not taken:
            if lends is None:
                self._adopting[sl] = True
            words = self.keeper.pool.page_words  # (with page words: theirs now, compared at the take-over)
            rec.adopt.append((a, a + m, sl[:m], dst[:m].copy(), hids[:m],
                              None if words is None else words.memory[sl[:m]]))
            rec.pages[a:a + m] = sl[:m]  # (what its row maps: the D checksum digests these)
            rec.nbytes["land_bytes_adopted"] += m * self.rank.cfg.page_bytes
            if m < n:
                rec.nbytes["land_tail_copies"] += 1
                rec.nbytes["land_tail_copied_bytes"] += (n - m) * self.rank.cfg.page_bytes
            return m
        c = self.rank.counters
        if taken:  # (another landing's plan takes them over: a copy now, as without the switch, not a recompute)
            name = "land_copy_adopting"
            c["land_copy_adopting_pages"] += b - a
            c["land_copy_adopting_bytes"] += (b - a) * self.rank.cfg.page_bytes
        else:
            name = "land_adopt_fallback_" + ("partial" if held.any() else "running")
        c[name] += 1
        if name not in self._fallback_said:
            self._fallback_said.add(name)
            self.rank.say(f"hit prefix {rec.ref}: pages of this rank's pool copied, not taken over (counted {name}, "
                          "said once)")
        return 0

    def _tier_keys(self, x: dict):
        """(READY gen_land_tier) Each member's buffers for P-tier load ``x``, when this rank reads it: every member
        known, their buffers covering this rank's, an export-epoch reader to check their words after; else None."""
        mover = self.rank.mover
        if not self.tier_reads or "members" not in x or mover.epoch_reader is None:
            return None
        keys = [frozenset((mover.peers.get(m["name"]) or {}).get("hbm") or ()) for m in x["members"]]
        return keys if {b.key for b in mover.bufs} <= frozenset().union(*keys) else None

    def _post_members(self, rec: Landing, x: dict, a: int, b: int) -> None:
        """One READ per member of its own layers of a P-tier copy; its word and hold slots are checked once the reads
        ended (``_epochs_hold``): a member that let the pages go fails this landing alone. With SID words (READY
        tier_sid_words) the label has no hold: each page read is checked against its SID's word, SID + 1."""
        mover = self.rank.mover
        sids = P.unpack(x["slots"], np.uint64)[:b - a] + np.uint64(1) if self.tier_sid else None
        for m, pages, keys in zip(x["members"], x["member_slots"], self._tier_keys(x)):
            pg = P.unpack(pages)[:b - a].astype(np.int64)
            tok = {} if sids is None else {"pages": pg, "tokens": sids}
            rec.epochs += ((m["name"], {**m["epoch"], "read_a": a, "read_b": b, **tok}),)
            src = Source("gpu", int(x["src"]), m["name"], a, b, pg)
            for read in mover.prepare(src, rec.pages[a:b], keys):
                h, n = mover.post_read(read)
                rec.handles.append(h)
                rec.nbytes["land_bytes_remote"] += n

    def _copy(self, rec: Landing, key: str, ext) -> None:
        da, sa, nb = ext
        if nb.size:
            # (one copy budget with the demotions; a landing is on its request's way, a demotion is lazy)
            rec.jobs.append(self.rank.mover.pacer().submit(da, sa, nb, first=True))
            rec.nbytes[key] += int(nb.sum())

    def _settled(self, rec: Landing) -> bool:
        """Whether every read of ``rec`` ended (a failed copy once its stream drained); then its end, unless its
        deadline ended it before (its pages are SGLang's again now)."""
        for job in rec.jobs:
            if not job.done() or job.error is not None and not job.quiet:
                return self._past(rec)
        nic = self.rank.mover.nic
        while rec.handles:
            st = nic.state(rec.handles[-1])  # (releases an ended handle: asked once)
            if st == "PROC":
                return self._past(rec)
            rec.handles.pop()
            if st != "DONE":
                rec.why = rec.why or "read"
        if rec.why is None and any(job.error is not None for job in rec.jobs):
            rec.why = "read"
        rec.jobs, rec.quiet = (), True
        if rec.ended:
            self.rank.counters["land_deadline_ended"] += 1
            return True
        if rec.why is None and rec.cancelled:
            rec.why = "cancelled"
        if rec.why is None and rec.epochs and not self._epochs_hold(rec):
            rec.why = "epoch"
        if rec.why is None and rec.check is not None:  # (digested before SGLang has the pages)
            self.check.landed(rec, self.rank.mover)
        if rec.why is None and rec.adopt:  # (the scheduler thread takes them over at its poll, then this says it)
            rec.ended, rec.adopting = True, True
            return True
        self._end(rec, rec.why)
        return True

    def _past(self, rec: Landing) -> bool:
        now = self.rank._clock()
        if not rec.ended and now > rec.deadline:
            self._end(rec, "deadline")  # (its grant ends: it fails now, its pages kept until its reads ended)
        if not rec.held and now > rec.deadline + HELD_S:
            rec.held = True
            self.rank.counters["land_held_past_deadline"] += 1
            self.rank.say(f"hit prefix {rec.ref}: reads still running {now - rec.t0:.0f} s after its GEN_ADMIT, "
                          f"{rec.k} pages held")
        return False

    def _epochs_hold(self, rec: Landing) -> bool:
        mover = self.rank.mover
        others = tuple(e for e in rec.epochs if e[0] != mover.name)
        if not all(self._own_holds(label) for o, label in rec.epochs if o == mover.name):
            self.rank.counters["land_own_hold_moved"] += 1
            return False
        try:
            return not others or bool(mover.epoch_reader.validate(others, self.rank.cfg.admit_timeout_s))
        except Exception:  # noqa: BLE001 - an unreadable word fails this landing
            return False

    def _own_holds(self, label) -> bool:
        """This rank's own pages read under their hold: its own word and hold slots, read in its memory once the copy
        ended, still hold the granted values (a retract or a d_yield reclaim moves the slot before it frees a page);
        under page tokens its word and each page's word (a take-over moves a hold, no page's bytes: it passes)."""
        e = self.rank.mover.epoch
        if bytes(label["source_process"]) != e.identity.source_process or int(label["export_epoch"]) != e.word.value:
            return False
        if "tokens" in label:
            t, c = label["tokens"], self.rank.counters
            c["land_own_token_checks"] += 1  # (another rank's: its mover's read_token_checks, EpochReader)
            c["land_own_token_pages"] += int((t != 0).sum())
            return bool((e.pages.memory[label["pages"][t != 0]] == t[t != 0]).all())
        return all(int(e.holds.memory[int(s)]) == int(g) for s, g in label.get("holds", ()))

    def said_end(self, rec: Landing, why) -> None:
        """(pool thread) The LANDED of a landing whose take-over the scheduler thread did (``why`` None) or could not
        do; its state is set already."""
        if why is None:
            self.rank.counters["land_adopted"] += 1
            if rec.nbytes["land_bytes_lent"]:  # (ATRIUM_D_LAND_LEND: some of its pages other rows map too)
                self.rank.counters["land_lent"] += 1
        self._end(rec, why, state=False)

    def _end(self, rec: Landing, why, said: bool = True, state: bool = True) -> None:
        """The landing's end: LANDED (rung 2 when ``why`` is None, else rung 4) unless no GEN_ADMIT was sent
        (``said``) or the rank lost the service since (a new boot), then its state, last (``state``). A landing that
        ended on a rank that lost the service since its GEN_ADMIT fails (its grant may be gone)."""
        rank, c = self.rank, self.rank.counters
        rec.ended = True
        if rec.adopt and self._adopting is not None:  # (taken over or not: another plan may take them over again)
            self._adopting[np.concatenate([x[2] for x in rec.adopt])] = False
        if rec.own is not None:  # (its own pool's read ended, or it failed: a copy still running lands nowhere)
            rank._orders.append(YieldItem("unread", rec.own))
            rec.own = None
        live = rec.boot == rank.boot and not rank.degraded
        if why is None and live:
            c.update(rec.nbytes)
            c["land_ok"] += 1
            rank.ch.send({"t": P.LANDED, "req": rec.ref, "ok": True, "rung": 2})
            if state:
                rec.state = LANDED
            return
        why = why or "service_lost"
        c["land_cancelled" if why == "cancelled" else f"land_fail_{why}"] += 1
        if said and live:  # (a cancel lets it go: SGLang may pick the request again, a new GEN_ADMIT)
            rank.ch.send({"t": P.LANDED, "req": rec.ref, "ok": False, "rung": 4,
                          **({"cancelled": True} if why == "cancelled" else {})})
        if state:
            rec.state = FAILED


def attach(rank, scheduler) -> bool:
    """Offer this decode rank's lander to SGLang, before the rank's first hello: once SGLang took it the rank declares
    CAP_GEN_PREFIX_LANDING, runs it, and reads from every arena and decode rank it may land from (the mover's
    ``reads_peers``). False (nothing declared): not a rank that lands them (an attention-TP member, a pool of two
    layer groups), or SGLang refused it (its switch SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE off, or a decode
    configuration it does not take)."""
    if not C.HIT_PREFIX[0](rank.caps) or rank.role != "gen" or rank.mover is None or rank.cfg.groups:
        return False
    lander = Lander(rank)
    every = PrefillSettings.read("checksum")
    if every and PrefillSettings.read("checksum_d"):
        from .landcheck import LandCheck

        lander.check = LandCheck.build(rank.mover, rank.cfg.tpb, every, PrefillSettings.read("checksum_d_corrupt"))
    if not scheduler.disagg_decode_prealloc_queue.attach_hit_prefix_lander(lander):
        rank.say("hit prefix: SGLang took no lander (its switch is off or its decode configuration does not take "
                 "one): not declared")
        return False
    rank.lander, rank.hit_prefix, rank.mover.reads_peers = lander, True, True
    return True
