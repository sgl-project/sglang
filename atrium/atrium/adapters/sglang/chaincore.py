# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected chain tier on c2: native peer reads and pick-owned local pages, with main's wait/QUIET boundaries.

Startup selects this class with the service decoder and the engine's explicit page-handover capability.
Queued lookups carry hints only. The engine pre-LOAD call claims local pages; the normal load then passes its
accepted set to ADMIT and queues no local copy. Only payload destinations enter the native ID producer.
"""

import itertools
import time

import numpy as np

from atrium.service import protocol as P

from . import adoptedids
from .arenamem import device_thread
from .chainadopt import EMPTY, Bridge, Pick
from .chaincounter import Counter
from .chainpick import LatePicks, Plan, early_picks, ordinary_prefix, submitted
from .chainnative import ChainPoster
from .chainprepared import Poster, Prepared
from .linker import READY, LinkerCore, sub_source
from .loads import ReadPrepFailure
from .notify import REQ_MOVED
from .pageids import BatchCopies
from .schedpost import DeferredLogger, PostQueue
from .settings import PrefillSettings
from .ppfwd import AtPick
from .tieradopt import TierAdopter
from .tierstate import TierSource

log = DeferredLogger("atrium.sglang.p")
ADVISED = (P.ADVICE, P.READVICE)


class NativeTierCore(LinkerCore):
    chain_retry = True

    def __init__(self, rank, mover, relay, stage, *, tier, early=False, torch=None, **kw):
        # Construct common state without starting main's native owner. The selected owner is installed before
        # any worker starts; the ordinary constructor and its classes remain unchanged when this is not selected.
        start = kw.pop("start_thread", True)
        kw["native_post"] = False
        super().__init__(rank, mover, relay, stage, start_thread=False, **kw)
        self.counter.__class__ = Counter
        self.tier, self.torch = tier, torch
        self.failed_claims = []
        self.adopted_at = None
        self.adopted = {}  # rid -> its pick's receipt of adopted pages, reparked at its prefill end (tierrepark)
        self.attempts = itertools.count()  # stage 0: each pick's token (Pick.attempt)
        poster = Poster if early else ChainPoster
        self.poster = poster(mover, self.counter.order, bind=torch is not None,
                             grant_wait_ms=kw.get("grant_wait_ms", 25.0), stage=stage.stage, core=self)
        if not early:
            self.poster.short = Prepared(self.poster, None)
        # (as LinkerCore with its own poster: native batches, no condition wait or CPU wait on the scheduler, and the
        # load queue that takes no producer lock and flushes the scheduler's deferred log records)
        self.counter.native = True
        self.q = PostQueue()
        self.poster.log_wake = self.q.wake
        self.picks = early_picks if early else LatePicks
        self.lstats.update(start_first_us=0, native_stuck=0, grants_late=0, grant_expired=0, grant_wait_us=0)
        self.gstats.update(pick_granted=0, pick_short_late=0, pick_too_late=0)
        self.stats.update(tier_fail_ordinary_lost=0, tier_fail_ordinary_lost_blocks=0,
                          adopted_id_us=0, adopted_id_loads=0, adopted_id_batches=0,
                          lookup_own_capped=0, lookup_own_capped_pages=0)
        adopter = TierAdopter(tier, stage.stage, rank.cfg.name, rank.tier_export.identity.source_process)
        self.adoption = Bridge(adopter, relay)
        every = PrefillSettings.read("fail_pick_every")
        if every and self.lead:
            self.load = FailPickEvery(self, every)
            log.warning("ATRIUM_SGL_P_FAIL_PICK_EVERY=%d: stage 0 fails every %d-th pick load alone (a test arm)",
                        every, every)
        decode = rank._plan_of

        def plan_of(message, ref, n):
            plan = decode(message, ref, n)
            advised = message.get("t") in ADVISED  # (read_at_pick: what its pick binds, rankpick._advise_plan)
            if not advised and (message.get("plan_id") is None or message.get("void")
                                or message.get("replace") is not None):
                return plan
            return Plan(self.poster, plan, rank.loc)

        rank._plan_of = plan_of
        if getattr(rank, "grant_trace", None) is not None:
            from .chaintrace import install

            install(self, early)
        tier._reap_kept = lambda: None  # (no Python peer read to reap: its reads are native)
        tier.attach(self, kw["make_group"])
        if start:
            self.thread = device_thread(self._run, self.device, "atrium-p-load")
            self.thread.start()
            self.land_thread = device_thread(self._land_run, self.device, "atrium-p-land")
            self.land_thread.start()

    def lookup(self, rid, tail_pages, window_pages=0):
        dev, n, pick = self.dev_pages.pop(rid, 0), 0, None
        self.adopted.pop(rid, None)  # (an earlier attempt's pages went back with its abort)
        if self.lead:
            if rid in self.used:
                self.stats["lookup_reused"] += 1
            elif self.rank.exec_plan_state(rid) == READY:
                advice = self.rank.exec_advice(rid)
                if advice and self.reads:
                    n = max(0, min(advice[0] - dev, tail_pages))
                    own = self.rank.exec_tier_advice(rid) if n else None
                    hint = None if own is None else own.member(0)
                    if hint is not None and hint.ranges:  # (only a request with an own-tier hint walks the tier)
                        n = self._held_own(hint, dev, n)
                    if n:
                        pick = Pick(advice[1], () if own is None else own.own_by_member, None, next(self.attempts))
            self.relay.put(rid, "l", (n, dev, pick))
        else:
            found, value = self.relay.take(rid, "l")
            if not found:
                self._complain("pp_missing_lookup", "no stage-0 lookup verdict for %s; no hit", rid)
            else:
                n, dev0, pick = value
                if dev0 != dev or n > tail_pages:
                    self._complain("pp_lookup_mismatch", "%s stage-0 lookup dev=%d n=%d, here dev=%d tail=%d",
                                   rid, dev0, n, dev, tail_pages)
                if pick is not None:
                    self.rank.exec_pick_alias(rid, pick.ref)
        self.stats["lookups"] += 1
        if n:
            self.planned[rid] = (pick, dev, n)
            self.stats["lookup_hits"] += 1
            self.stats["lookup_hit_pages"] += n
        else:
            self.planned.pop(rid, None)
        return n

    def landable(self, rid):
        """(ATRIUM_SGL_HIT_PREFIX, unless its adopted pages are parked again: rank.tier_repark) Tokens of rid's
        planned hit a decode rank can land from their source, which SGLang may free after the forward
        (Req.disagg_hit_prefix_landable_len): up to its first own-tier page. The pick adopts those pages as the
        request's only copy, so the hand-off carries them. None: the hit holds no own-tier page. Stage 0's hints on
        every stage: the stages free the same prefix."""
        pick, dev, n = self.planned.get(rid, (None, 0, 0))
        hint = pick.hints[0] if pick is not None and pick.hints else None
        own = [max(x, dev) for x, _, k in hint.ranges if x + k > dev and x < dev + n] if hint is not None else ()
        return min(own) * self.stage.page_size if own else None

    def _held_own(self, hint, dev, n):
        """Stage 0's match: the hit ends at the first advised own page this stage reclaimed since the ADVICE. The engine
        sizes the request here and cannot shorten it at the claim; a reclaim between the two still fails that claim."""
        end = self.adoption.adopter.present_end(hint, dev, dev + n)
        if end < dev + n:
            self.stats["lookup_own_capped"] += 1
            self.stats["lookup_own_capped_pages"] += dev + n - end
        return end - dev

    def claim_local(self, rid, logical_a, logical_b):
        """Engine pre-LOAD boundary: returned pages are engine-owned, including its ordinary abort path."""
        pick, dev, n = self.planned[rid]
        if pick.claim is EMPTY:
            return None
        pick = self.adoption.claim(rid, pick, logical_a, logical_b)
        self.planned[rid] = (pick, dev, n)
        receipt = pick.claim.receipt
        if receipt is not None and receipt.accepted:
            if self.rank.tier_repark:
                self.adopted[rid] = receipt
            if self.lead:
                # Ownership has left the tier even if FULL allocation or PREPARE later aborts. The same pick ADMIT
                # records that transfer now; load does not send it a second time. No abort callback is needed.
                self.rank.exec_tier_pick(rid, dev + n, pick.claim.accepted_hint, pick.attempt)
        return receipt

    def repark(self, rid, n):
        """(tierrepark, SGLang's hit prefix release) The pages rid's pick adopted below page ``n`` stay here, parked
        again as the tier's copy of their blocks (``PTierChain.repark``): the (position, SID, count) rows parked."""
        receipt = self.adopted.pop(rid, None)
        if receipt is None:
            return ()
        rows, k = [], 0
        for pos, sid, count in receipt.accepted:
            count = min(count, n - pos)
            if count <= 0:
                break
            rows.append((pos, sid, count))
            k += count
        if rows:
            self.tier.repark(-1 - receipt.attempt.attempt, rows, receipt.pages[:k], rid)
        return rows

    def load(self, rid, slots, window_slots=None):
        item = self.planned.pop(rid, None)
        if item is None:
            self.stats["load_unplanned"] += 1
            return False
        if self.failure is not None:
            self.stats["load_after_fatal"] += 1
            return False
        pick, dev, n = item
        ps = self.stage.page_size
        if len(slots) != n * ps:
            self._complain("load_len_mismatch", "%s: load of %d slots for %d planned pages", rid, len(slots), n)
            return False
        receipt = pick.claim.receipt
        if self.lead:
            if receipt is None or not receipt.accepted:
                self.rank.exec_tier_pick(rid, dev + n, pick.claim.accepted_hint, pick.attempt)
        elif not self.rank.read_at_pick:  # (read_at_pick: no PLAN is owed here)
            self.rank.exec_picked(pick.key)
        self.stats["pick_loads"] += 1
        if self.copies is None:
            self.copies = BatchCopies(self.poster.ring if self.check is None else None)
        if receipt is not None and receipt.accepted:
            before = time.perf_counter_ns()
            ids = adoptedids.take(self.copies, slots, ps, dev, receipt, self.torch)
            self.stats["adopted_id_us"] += (time.perf_counter_ns() - before) // 1000
            self.stats["adopted_id_loads"] += 1
            if self.adopted_at != self.counter.producer_index:
                self.adopted_at = self.counter.producer_index
                self.stats["adopted_id_batches"] += 1
        else:
            ids = self.copies.take(slots, ps)
        if receipt is not None and receipt.failed:
            self.failed_claims.append((rid, pick))
        self.queued[rid] = (pick, dev, n, ids)
        self.used.add(rid)
        self.stats["loads"] += 1
        self.stats["load_pages"] += n
        return True

    def _reads(self, jobs, get, grant=None):
        """Payload and optional checksum slices only. Own coverage never dereferences a destination-ID hole."""
        reads = []
        try:
            for rid, (plan, dev, n, ids, *_) in jobs.items():
                dst = get(ids)
                if isinstance(plan, AtPick):
                    plan = grant(rid, plan.key, dev + n)
                    if plan is None:
                        continue
                covered = 0
                for src in plan.sources:
                    lo, hi = max(src.a, dev), min(src.b, dev + n)
                    if lo >= hi:
                        continue
                    covered += hi - lo
                    if isinstance(src, TierSource) and src.loc == self.rank.loc:
                        continue
                    reads.append((rid, sub_source(src, lo, hi), dst[lo - dev:hi - dev]))
                if covered != n:
                    raise RuntimeError(f"{rid}: plan v{plan.version} sources cover {covered} of pages [{dev}, {dev+n})")
            return reads
        except Exception as error:  # (as LinkerCore._reads: this request alone fails; ReadPrepFailure.remainder)
            if "rid" not in locals():
                raise
            while reads and reads[-1][0] == rid:
                reads.pop()
            raise ReadPrepFailure(rid, reads) from error

    def _start_native(self, b, jobs):
        before = time.perf_counter_ns()
        copies, self.copies = self.copies, None
        b.copies = copies
        if copies is not None:
            self.stats["ids_allocs"] += copies.allocs
            self.stats["ids_ring_full"] += copies.full
        picks = self.picks(self, b, jobs)
        failures = None
        if self.failed_claims:
            failures = np.zeros(len(jobs), np.uint8)
            for rid, pick in self.failed_claims:
                if rid in jobs and jobs[rid][0] is pick:
                    failures[picks.indices[rid]] = 2
            self.failed_claims.clear()
        try:
            try:
                reads = self._reads(jobs, lambda ids: ids, picks.at_start)
            except ReadPrepFailure as error:
                reads = error.remainder(self, b, jobs, lambda ids: ids, picks.at_start)
            if self.check is not None:
                self.check.planned(reads)
            fence = getattr(self.fence, "cuda_stream", self.fence)
            self.poster.start(b, reads, {rid: k for k, rid in enumerate(jobs)},
                              None if copies is None else copies.handle(), fence, picks.pend(), failures)
        except Exception as error:
            submitted(picks, False)
            b.error = f"not posted natively: {error!r}"
            self._complain("native_refused", "load batch %d %s", b.index, b.error)
            b.group.cancel()
            b.armed.set()
            if copies is not None:
                copies.ids_read[0] = 1
            picks.drop()
            return
        submitted(picks, True)
        picks.hand()
        self.stats["native_batches"] += 1
        self.stats["start_us"] += (time.perf_counter_ns() - before) // 1000

    def ordinary_prefix(self, rid):
        entry = self.rid_batch.get(rid)
        if entry is None:
            return 0
        b, k = entry
        if b.error is not None or b.fatal_error is not None or b.group.ordinary_failed(k):
            return 0
        dev, n, ranges = b.chain_ordinary[k]
        return ordinary_prefix(ranges, dev, n) * self.stage.page_size

    def remember_prefix(self, rid, attempt, prefix):
        entry = self.rid_batch.get(rid)
        if entry is not None:
            group = entry[0].group
            if getattr(group, "chain_prefix", None) is None:
                group.chain_prefix = {}
            group.chain_prefix[rid, attempt] = prefix

    def agreed_prefix(self, rid, attempt):
        """The all-stage prefix the release consensus brought back for this attempt (remembered only then), else 0."""
        entry = self.rid_batch.get(rid)
        saved = None if entry is None else getattr(entry[0].group, "chain_prefix", None)
        return 0 if saved is None else saved.get((rid, attempt), 0)

    def retry_picked(self, rid, prefix_tokens, expected):
        missing = max(0, expected - prefix_tokens) // self.stage.page_size
        if missing:
            self.stats["tier_fail_ordinary_lost"] += 1
            self.stats["tier_fail_ordinary_lost_blocks"] += missing

    def load_requeued(self, rid):
        super().load_requeued(rid)
        self.adopted.pop(rid, None)

    def _land(self, b):
        refs = self.batches.pop(b.index, None)
        self.counter.batches.pop(b.index, None)
        if refs is None:
            return
        group, whole = b.group, b.error is not None or b.fatal_error is not None
        outcomes = tuple((not (whole or group.req_failed(k)),
                          "epoch" if not whole and group.req_why(k) == REQ_MOVED else None)
                         for k in range(len(refs)))
        b.chain_landing.finish(outcomes)
        failed = sum(not ok for ok, _ in outcomes)
        if self.check is not None:
            for (rid, _), (ok, _) in zip(refs, outcomes):
                current = self.rid_batch.get(rid)
                if current is not None and current[0] is b:
                    self.check.landed[rid] = ok
        self.lstats["land_batches"] += 1
        self.lstats["land_requests_moved"] += sum(why == "epoch" for _, why in outcomes)
        if failed:
            self.lstats["land_batches_failed"] += 1
            self.lstats["land_requests_failed"] += failed
            state = group.state()
            log.error("ATRIUM_SGL P stage %d: load batch %d: %d of %d requests failed (%s)",
                      self.stage.stage, b.index, failed, len(refs), b.error or state)
            if state == "deadline":
                self.q.put((b, None))

    def reset(self):
        batches = {**self.counter.kept, **self.counter.batches}
        given, kept = self.counter.reset()
        for index in given:
            refs = self.batches.pop(index, ())
            if refs:
                batches[index].chain_landing.finish(tuple((False, None) for _ in refs))
        for job in self.queued.values():
            self.rank.exec_pick_unread(job[0].key)
        self.queued.clear()
        self.failed_claims.clear()
        self.adopted.clear()
        self.stats["reset_landed_failed"] += sum(len(batches[i].refs) for i in given)
        self.tier.reset()
        if kept:
            self.failure = self.failure or f"reset: load batches {kept} not quiet"
            raise RuntimeError(f"linker reset: the reads of load batches {kept} may still land; they are kept")

    def forget(self, rid):
        super().forget(rid)
        self.adopted.pop(rid, None)

    def close(self):
        try:
            super().close()
        finally:
            self.tier.close()


class FailPickEvery:
    """``ATRIUM_SGL_P_FAIL_PICK_EVERY`` (a test arm, stage 0 alone): every ``every``-th pick load of this stage fails
    alone at its batch start, as a failed own-tier claim does (its failure byte), while the other stages read theirs:
    a stage-0-only failure, voided on every stage; the request recomputes. Without the switch nothing of this runs."""

    def __init__(self, core, every: int):
        self.core, self.load, self.every, self.n = core, core.load, every, 0
        core.stats["fail_pick_injected"] = 0

    def __call__(self, rid, slots, window_slots=None):
        if not self.load(rid, slots, window_slots):
            return False
        self.n += 1
        if self.n % self.every == 0:
            self.core.failed_claims.append((rid, self.core.queued[rid][0]))
            self.core.stats["fail_pick_injected"] += 1
        return True
