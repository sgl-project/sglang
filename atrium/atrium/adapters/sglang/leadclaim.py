# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ATRIUM_SGL_P_LEAD_PICK_READ (READY "lead_pick", the service's lead_pick_reads): every pipeline stage lands a held
pick's hit in pages no decision touches before its own pick, so a later stage reads its part at stage 0's pick and the
source's transfer hold ends at the last stage's last byte instead of after the pipeline's stagger.

The lead claim (scheduler thread, each stage's pre-allocation claim of the request: the engine's page handover,
``claim_local``). Stage 0, for a hit from page 0 with no own-tier row, only when its allocator has fewer free pages
than the hit's n (else SGLang's allocation takes free pages and evicts nothing: no lead claim, lead_claim_free_ample),
takes the n pages an eviction of n pages would take (``PTierChain.lead_take``: ``parked.reclaim``, the cheapest parked
pages of any landing, a repark's included, each row with its landing's key) and hands them to the request as its hit
pages: FULL allocates nothing for the hit. It relays the rows [[SID, count, owner], ...] ("L"; None: no lead claim)
and its ADMIT names them ("lead"): the directory drops those SIDs from the tier in that call, before it sends
LEAD_PICK. Every later stage takes the same rows at its own claim (``lead_apply``), so counts, parked sets and verdicts
change at the same logical point on every stage; only page ids differ. Fewer parked pages than n: no lead claim
(lead_claim_short); the request allocates and reads at each pick, as without the switch.
With ATRIUM_SGL_P_LEAD_CLAIM_SHORTFALL stage 0 takes only the k = n - free pages its free ones lack, as SGLang's own
allocation of n pages would evict: its rows are the hit's last k logical pages, FULL allocates the first n - k from
free, and every later stage applies the same rows at the same positions (k is the rows' count, never a stage's own free
count). A partial claim has no LEAD_PICK (the service sends none: the hold would still last until the pick read of the
other n - k pages): every stage reads the whole hit at its own pick, into its claimed and its allocated pages.

LEAD_PICK {req, n, lead} (a later stage's pool thread, ``LeadPicks.lead``): once this stage holds each row's landing
under the row's owner key (the landing that was parked at stage 0's claim; an earlier landing of those SIDs, which an
adoption on this stage may still hand to a request, is not it), its pages of those SIDs stay parked until its claim and
no decision of its passes before that claim names them, so it reads its prepared ADVICE plan into them now, as a job of
its own (a one-request group on the background slab, no readiness word and no fence; the same post-read checks as a pick
read), after moving its hold slots of those landings and the pages' generations on (a read of them already in flight
fails its check; with SID words, ATRIUM_SGL_P_TIER_SID_WORDS, those pages' words go to 0 and no slot moves, so a reader
of the landing's other pages is not touched). Its QUIET (landing thread) sends its LANDED "advised" at once. A landing
not applied here yet (lead_pick_unlanded: no hold of that owner here), or a plan it cannot read early, leaves the read
to the claim, into the same pages.

The stage's claim: one ``dict.setdefault`` per request decides between the two threads: the early job (its pages are
the request's, nothing is read at the pick; one still in flight has that batch's forward wait on its group's layer
flags, ``LeadCounter``; its failure is that request's ``load_failed``, so only it recomputes), or the read at the pick
into the same pages (a LEAD_PICK after it reads nothing: lead_pick_late). A follower that cannot take stage 0's rows
(pp_lead_claim_diverged) gives back what it took and fails that request alone; pages its early job may still write go
back to SGLang only once that job is quiet (``LeadPicks.give_back``: the first batch start after its QUIET), never at
that abort. The engine frees a receipt's pages on its own only when its handover raises, which ends its scheduler.

Counters: stage 0 lead_claims, lead_claim_pages, lead_claim_short, lead_claim_free_ample, lead_claim_free_pages_sum (the
allocator's free pages at each claim, below n: a native allocation would have taken those first), lead_claim_over_pages
(those pages, taken from the tier although free: 0 with the shortfall switch), lead_claim_partial (0 < k < n),
lead_claim_ns; every stage lead_claim_applied, pp_lead_claim_diverged, lead_claim_residual_pages (pages of the touched
landings left parked: their readers fail falsely until the stage's claim relabels them; none with SID words),
lead_claim_kept_pages; later stages lead_pick_posted, lead_pick_taken, lead_pick_waited (taken while in flight),
lead_pick_late, lead_pick_unlanded, lead_pick_failed, lead_pick_unadvised, lead_pick_owned (an own-tier row: read at its
pick), lead_pick_slot_advances."""

import time
from typing import NamedTuple

import numpy as np

from .chainadopt import EMPTY, Claim, Pick
from .chaincore import NativeTierCore
from .chaincounter import Batch, Counter
from .notify import REQ_MOVED
from .pageids import HostPages

OWN = "own"
_NONE = np.empty(0, np.int64)
_NONE.flags.writeable = False


class LeadReceipt(NamedTuple):
    """A lead claim's handover receipt (the engine's ``claim_local`` result): (logical, SID, count) rows ``accepted``
    and their ``pages``, the request's from now on; ``failed``: this stage could not take stage 0's ``rows``, and the
    request fails alone. Its pages are read into, as pages FULL allocates (``read_into``: adoptedids.take)."""
    accepted: tuple
    pages: np.ndarray
    failed: bool
    rows: list
    read_into = True


def lead_receipt(rows, pages, a: int) -> LeadReceipt:
    accepted, pos = [], a
    for sid, k, _ in rows:
        accepted.append((pos, int(sid), int(k)))
        pos += k
    pages.flags.writeable = False
    return LeadReceipt(tuple(accepted), pages, False, rows)


class Job:
    """One early read of request ``ref``'s pages [0, n) into this stage's ``pages`` of its lead rows. ``taken``: a
    claim took it; ``back``: the request was released here first (its QUIET sends no LANDED)."""
    __slots__ = ("ref", "n", "pages", "group", "taken", "back")

    def __init__(self, ref, n, pages, group):
        self.ref, self.n, self.pages, self.group = ref, n, pages, group
        self.taken = self.back = False


class LeadBatch(Batch):
    """A job's native batch: no counter index, landed by the landing thread as any batch."""
    __slots__ = ("job",)


class LeadCounter(Counter):
    """The layer counter with the waits of early groups still in flight at the claim of a batch's requests: ``lead``,
    counter index -> [groups, highest layer waited], each layer waited on every group as on the batch's own."""

    def wait_until(self, threshold: int) -> None:
        w = self.lead.get(self.consumer_index) if self.lead else None
        if w is not None and threshold > w[1]:
            if self.capturing():
                raise RuntimeError("native reads require uncaptured GPU stream waits")
            stream, (groups, done) = self.current_stream(), w
            for layer in [*(self.extra if done < 0 else ()), *self.notify_index[done + 1:threshold + 1]]:
                for g in groups:
                    g.wait_layer(stream, layer)
            w[1] = threshold
        super().wait_until(threshold)

    def set_consumer(self, index: int) -> None:
        if self.lead:
            for i in [i for i in self.lead if i < index]:
                del self.lead[i]
        self.consumer_index = index

    def reset(self) -> tuple:
        self.lead.clear()
        return super().reset()


class LeadPicks:
    """A later stage's early reads: ``jobs`` (request -> its Job, or OWN once its claim came first; pool and scheduler
    threads, one ``setdefault`` each), ``taken`` (scheduler thread: rid -> the Job its claim took, until released)."""

    def __init__(self, core, make_group):
        self.core, self.rank, self.make_group = core, core.rank, make_group
        self.jobs = {}
        self.taken = {}
        self.waits = []  # (scheduler thread) groups still in flight at their claim, for the next batch's forward
        self.kept = []  # (scheduler thread) (group, pages) a failed claim took: back to SGLang once the group is quiet
        core.gstats.update(lead_pick_posted=0, lead_pick_late=0, lead_pick_unlanded=0, lead_pick_failed=0,
                           lead_pick_unadvised=0, lead_pick_owned=0, lead_pick_slot_advances=0)
        core.stats.update(lead_pick_taken=0, lead_pick_waited=0)

    # ---- pool thread
    def lead(self, ref: str, n: int, rows) -> None:
        """LEAD_PICK of request ``ref``: post its advised plan's pages [0, n) now into this stage's pages of ``rows``."""
        g, rank, tier = self.core.gstats, self.rank, self.core.tier
        if self.jobs.get(ref) is OWN or ref in rank._advised_gone:
            g["lead_pick_late"] += 1
            return
        prepared = rank._advised.get(ref)
        if (prepared is None or prepared.plan is None or prepared.plan.resume_pages < n or n <= 0
                or sum(int(k) for _, k, _ in rows) != n):
            g["lead_pick_unadvised"] += 1
            return
        if prepared.mapping.owned[0]:  # (its own tier's rows are adopted at its pick)
            g["lead_pick_owned"] += 1
            return
        holds = [tier.holds.get(owner) for _, _, owner in rows]
        try:
            if None in holds:  # (a landing this stage has not applied yet: its bytes may still change)
                raise KeyError
            pages = tier.parked.map_ranges([(sid, k) for sid, k, _ in rows])
        except KeyError:  # (or a run the scheduler is cutting this instant: its claim maps it)
            g["lead_pick_unlanded"] += 1
            return
        job = Job(ref, n, pages, self.make_group())
        if self.jobs.setdefault(ref, job) is not job:  # (its claim came first: it reads there)
            job.group.cancel()
            g["lead_pick_late"] += 1
            return
        if tier.sid_words is not None:  # (SID words: these pages' alone go to 0; a reader of the rest is not touched)
            tier.sid_words.store(pages, 0)
        if tier.sid_words is None or not rank.tier_sid_words:
            slots = {h[0] for h in holds}
            for slot in slots:  # (a reader of these landings' pages on this stage fails its check from now on)
                tier.gens.invalidate(slot, "drop")
            if tier.sid_words is None:
                tier._generation_store(tier.page_gen.ctypes.data, pages.ctypes.data, len(pages))
            g["lead_pick_slot_advances"] += len(slots)
        rank._advised.pop(ref, None)
        self._post(job, prepared)
        g["lead_pick_posted"] += 1

    def _post(self, job: Job, prepared) -> None:
        """The job's batch: its prepared plan bound to its pages, posted with no readiness word."""
        poster = self.core.poster
        b = LeadBatch(job.group, True)
        b.index, b.job = -1, job
        jobs = {job.ref: (None, 0, job.n, HostPages(job.pages, job, 0, job.n))}
        try:
            box, b.grants, _ = poster.bind([(job.ref, job.ref)], jobs, {}, {job.ref: prepared}, set(),
                                           poster.ring.arr, poster.ring.base, poster.short)
            poster.start(b, [], {job.ref: 0}, None, None, np.frombuffer(box, np.int64).reshape(-1, 6))
        except Exception as error:  # noqa: BLE001 - that request's read fails alone
            b.error = f"not posted natively: {error!r}"
            job.group.cancel()
            b.armed.set()
        self.core.q.put((b, jobs))  # (the load thread ends its job, the landing thread lands it)

    def quiet(self, job: Job, ok: bool, why) -> None:
        """The job is quiet: its LANDED "advised", unless its request was released here before any claim took it."""
        self.core.gstats["lead_pick_failed"] += not ok
        if not job.back:
            self.rank._advised_landed(job.ref, ok, why)

    def release(self, ref: str) -> None:
        """Request ``ref`` was released on this stage."""
        job = self.jobs.pop(ref, None)
        if isinstance(job, Job) and not job.taken:
            job.back = True

    # ---- landing thread
    def landed(self, b: LeadBatch) -> None:
        g = b.group
        whole = b.error is not None or b.fatal_error is not None
        ok = not (whole or g.req_failed(0))
        why = "epoch" if not ok and not whole and g.req_why(0) == REQ_MOVED else None
        self.rank._inq.append(("lead_quiet", b.job, ok, why))
        if self.rank.ch is not None:
            self.rank.ch.wake()

    # ---- scheduler thread
    def at_claim(self, ref: str):
        """The stage's claim of request ``ref``: its early Job, or None (its read is the pick's)."""
        job = self.jobs.setdefault(ref, OWN)
        return None if job is OWN else job

    def failed(self, rid: str):
        """None: not a request whose claim took a job; else whether its early read failed (final once the forward is
        past)."""
        job = self.taken.get(rid)
        return None if job is None else job.group.req_failed(0)

    def give_back(self, job, pages) -> None:
        """A failed claim's ``pages`` back to SGLang: at once, unless its early ``job`` may still write them; then they
        stay kept (counted lead_claim_kept_pages) and its group is waited on by the next batch's forward, whose start
        gives them back once the group is quiet (``reap``)."""
        if job is None or job.group.quiet:
            self.core.tier._gone(pages)
            return
        self.kept.append((job.group, pages))
        self.waits.append(job.group)
        self.core.stats["lead_claim_kept_pages"] += len(pages)

    def reap(self) -> None:
        """A batch's start (scheduler thread): the kept pages of quiet groups go back; the others stay kept, and the
        next batch's forward waits on their groups too."""
        kept, self.kept = self.kept, []
        for group, pages in kept:
            if group.quiet:
                self.core.tier._gone(pages)
            else:
                self.kept.append((group, pages))
                self.waits.append(group)

    def reset(self) -> list:
        """The linker's reset: every job no claim took is cancelled; the groups still in flight (their kept pages stay
        out of SGLang's pool)."""
        for job in self.jobs.values():
            if isinstance(job, Job) and not job.taken:
                job.group.cancel()
        live = [job.ref for job in self.jobs.values() if isinstance(job, Job) and not job.group.quiet]
        self.jobs.clear()
        self.taken.clear()
        self.waits.clear()
        if self.kept:
            self.reap()
            self.waits.clear()
        return live


class LeadTierCore(NativeTierCore):
    """NativeTierCore of every stage with the lead claim; a later stage's loads take early jobs, and its batches wait
    on those still in flight."""

    def __init__(self, rank, mover, relay, stage, *, tier, **kw):
        super().__init__(rank, mover, relay, stage, tier=tier, **kw)
        self.stats.update(lead_claims=0, lead_claim_pages=0, lead_claim_short=0, lead_claim_free_ample=0,
                          lead_claim_free_pages_sum=0, lead_claim_over_pages=0, lead_claim_partial=0,
                          lead_claim_ns=0, lead_claim_applied=0,
                          pp_lead_claim_diverged=0, lead_claim_residual_pages=0, lead_claim_kept_pages=0)
        self.lead_picks = None
        if not self.lead:
            self.counter.__class__, self.counter.lead = LeadCounter, {}
            make = getattr(kw["make_group"], "background", kw["make_group"])
            self.lead_picks = rank.lead_picks = LeadPicks(self, lambda: make(1))

    def claim_local(self, rid, logical_a, logical_b):
        pick, dev, n = self.planned[rid]
        if pick.claim is not EMPTY:
            return super().claim_local(rid, logical_a, logical_b)
        receipt = (self._claim_lead if self.lead else self._claim_follow)(rid, pick, dev, n, logical_a, logical_b)
        if receipt is not None:
            self.planned[rid] = (Pick(pick.ref, pick.hints, Claim(receipt, None, ()), pick.attempt), dev, n)
        return receipt

    def _claim_lead(self, rid, pick, dev, n, a, b):
        """Stage 0: the lead claim of a pick read from its ADVICE (a hit from page 0 with no own-tier row), relayed.
        Only when the hit would evict anyway: with n free pages SGLang's allocation takes those and keeps the tier."""
        rows = None
        if self.rank.lead_pick and dev == 0 and n > 0 and (a, b) == (dev, dev + n):
            st, tier, t0 = self.stats, self.tier, time.perf_counter_ns()
            free = tier.pool.free_pages()
            if free >= n:
                st["lead_claim_free_ample"] += 1
            else:
                k = n - free if self.rank.lead_claim_shortfall else n  # (the pages SGLang's allocation would evict)
                rows, pages = tier.lead_take(k)
                if rows is None:
                    st["lead_claim_short"] += 1
                else:
                    self._applied(rows)
                    st["lead_claims"] += 1
                    st["lead_claim_pages"] += k
                    st["lead_claim_free_pages_sum"] += free
                    st["lead_claim_over_pages"] += free + k - n
                    st["lead_claim_partial"] += k < n
            st["lead_claim_ns"] += time.perf_counter_ns() - t0
        self.relay.put(rid, "L", rows)
        if rows is None:
            return None
        # (the request's ADMIT names the rows: the directory drops them before it tells the later stages)
        self.rank.exec_tier_pick(rid, dev + n, None, pick.attempt, rows)
        return lead_receipt(rows, pages, a + n - len(pages))

    def _claim_follow(self, rid, pick, dev, n, a, b):
        """A later stage: stage 0's rows taken here, at the same logical point; its early job's pages if it has one."""
        found, rows = self.relay.take(rid, "L")
        if not found:
            self._complain("pp_lead_claim_diverged", "%s: no stage-0 lead claim verdict", rid)
            return None
        if rows is None:
            return None
        pages, short = self.tier.lead_apply(rows)
        self._applied(rows)
        job = self.lead_picks.at_claim(pick.ref)
        if short or job is not None and not np.array_equal(job.pages, pages):
            self._complain("pp_lead_claim_diverged", "%s: took %d of stage 0's %d lead pages%s", rid, len(pages), n,
                           "" if job is None else " (its early read's pages differ)")
            self.lead_picks.give_back(job, pages)  # (this stage allocates and reads the hit; the request fails alone)
            return LeadReceipt((), _NONE, True, rows)
        if job is not None:
            job.taken = True
            self.lead_picks.taken[rid] = job
            self.stats["lead_pick_taken"] += 1
        return lead_receipt(rows, pages, a + n - len(pages))  # (stage 0's k: its rows' count)

    def _applied(self, rows):
        tier = self.tier
        self.stats["lead_claim_applied"] += 1
        if tier.sid_words is None or not self.rank.tier_sid_words:  # (with SID words no page left parked is relabelled)
            self.stats["lead_claim_residual_pages"] += sum(tier.hold_live.get(o, 0) for o in {r[2] for r in rows})

    def load(self, rid, slots, window_slots=None):
        job = self.lead_picks.taken.get(rid) if self.lead_picks is not None else None
        if job is None or self.planned.pop(rid, None) is None:
            return super().load(rid, slots, window_slots)
        self.used.add(rid)  # (its pages are the early read's: nothing is read here)
        if not job.group.quiet:
            self.lead_picks.waits.append(job.group)
            self.stats["lead_pick_waited"] += 1
        return True

    def start(self):
        lp = self.lead_picks
        if lp is None or not lp.waits:
            return super().start()
        waits, lp.waits = lp.waits, []
        if lp.kept:  # (only while a failed claim keeps pages an early job may still write)
            lp.reap()
        i = super().start()
        if i < 0:  # (no read here: an index of no batch, for the forward's waits on the early groups)
            self.counter.producer_index += 1
            i = self.counter.producer_index
        self.counter.lead[i] = [waits, -1]
        return i

    def load_failed(self, rid):
        failed = None if self.lead_picks is None else self.lead_picks.failed(rid)
        if failed is None:
            return super().load_failed(rid)
        if failed:
            self.stats["chunk_discarded_after_fail" if rid in self.fail_seen else "failed_flag_seen"] += 1
            if rid not in self.fail_seen:
                self.fail_seen.add(rid)
                self.stats["failed_load_pages"] += self.lead_picks.taken[rid].n
        return failed

    def load_requeued(self, rid):
        if self.lead_picks is not None:
            self.lead_picks.taken.pop(rid, None)
        super().load_requeued(rid)

    def forget(self, rid):
        if self.lead_picks is not None:
            self.lead_picks.taken.pop(rid, None)
        super().forget(rid)

    def _land(self, b):
        if type(b) is LeadBatch:
            return self.lead_picks.landed(b)
        return super()._land(b)

    def reset(self):
        live = [] if self.lead_picks is None else self.lead_picks.reset()
        super().reset()
        if live:
            self.failure = self.failure or f"reset: early reads of {live[:4]} not quiet"
            raise RuntimeError(f"linker reset: the early reads of {live[:4]} may still land in tier pages")
