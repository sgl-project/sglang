# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The linker selected at startup for the prefill-HBM tier (``ptier.PTier``).

Only this subclass cuts lookups at missing parked pages and copies local tier sources before posting remote reads.
Its lookup and posting bodies are separate from ``LinkerCore`` so a tier-off request executes the unchanged linker.
"""

import logging
import time

from .layercounter import _Batch
from .linker import READY, LinkerCore, sub_source
from .loads import load_batch

log = logging.getLogger("atrium.sglang.p")


class TierCore(LinkerCore):
    """The linker of a stage with the tier: its lookups mark the parked pages they read and cut at the first one not
    parked, its loads read them as "local" sources; a read's marks go at its batch's finish, a cancel or a release."""

    def __init__(self, *args, tier, **kw):
        super().__init__(*args, **kw)
        self.tier = tier
        tier.attach(self, kw["make_group"])

    def lookup(self, rid: str, tail_pages: int, window_pages: int = 0) -> int:
        """Restorable pages of the tail after the device prefix (identical on every stage). With ``groups``: q alone,
        when FA, the same-q window snapshot of the last min(``window_pages``, n) pages (what SGLang loads) and the
        device prefix's own window (the rest) cover it."""
        cut = self.tier.stats["tier_read_cut"]
        dev = self.dev_pages.pop(rid, 0)
        n, plan = 0, None
        if self.lead:
            if rid in self.used:
                self.stats["lookup_reused"] += 1  # a re-queued request recomputes: its sources are no longer leased
            elif self.rank.exec_plan_state(rid) == READY:
                plan = self.rank.exec_plan(rid)
                if plan is not None and self.reads:
                    n = max(0, min(int(plan.resume_pages) - dev, tail_pages))
                    m = self.tier.cut(plan, dev, n)
                    if m < n:  # the pages past the first one no source covers are computed, not read
                        self.stats["plan_gap_cut"] += 1
                        self.stats["plan_gap_pages"] += n - m
                        n = m
                    if self.groups is not None and n and (dev + n != int(plan.resume_pages)
                                                          or plan.window(dev + n, min(window_pages, n)) is None):
                        n = 0  # (no snapshot ends short of q; never a partial window)
                        self.stats["window_cut"] += 1
            # the plan goes to every stage even with nothing of it to read (the server's own tree covers it): a stage
            # reports a plan it holds at its release, and the lease ends with the last stage's report
            self.relay.put(rid, "l", (n, dev, plan))
        else:
            found, val = self.relay.take(rid, "l")
            if not found:
                self._complain("pp_missing_lookup", "no stage-0 lookup verdict for %s; no hit", rid)
            else:
                n, dev0, plan = val
                if dev0 != dev or n > tail_pages:
                    # stage 0 saw another device prefix / tail: the stages have diverged
                    self._complain("pp_lookup_mismatch", "%s stage-0 lookup dev=%d n=%d, here dev=%d tail=%d",
                                   rid, dev0, n, dev, tail_pages)
                if plan is not None:
                    self.rank.exec_attach_plan(rid, plan)
        self.stats["lookups"] += 1
        if n:
            self.planned[rid] = (plan, dev, n) if self.groups is None else (plan, dev, n, min(window_pages, n))
            self.stats["lookup_hits"] += 1
            self.stats["lookup_hit_pages"] += n
        else:
            self.planned.pop(rid, None)
            if plan is not None:
                self.stats["lookup_covered"] += 1  # a plan with nothing to read past the device prefix
        if self.lead and self.tier.stats["tier_read_cut"] > cut and rid not in self.tier.cut_rids:
            self.tier.cut_rids.add(rid)
            self.tier._do(("cut",))
        self.tier.mark(rid, *(self.planned[rid][:3] if n else (None, 0, 0)))
        return n

    def load(self, rid: str, slots, window_slots=None) -> bool:
        if not super().load(rid, slots, window_slots):
            return False
        plan, dev, n, *rest = self.queued[rid]
        got = self.tier.resolve(rid, plan, dev, n)
        if got is None:  # (on every stage alike: the marks are)
            del self.queued[rid]
            self.stats["loads"] -= 1
            self.stats["load_pages"] -= n
            self.tier.stats["tier_read_replanned"] += 1
            self.rank.exec_landed(rid, False)
            return False
        self.queued[rid] = (got, dev, n, *rest)
        return True

    def run_batch(self, batch: _Batch, jobs) -> None:
        """One batch's reads: every (request, source run), all of this stage's buffers, posted layer by layer in the
        order the forward waits for them, then the group is armed. A failure cancels the group: the forward is
        released, finish() reports it. ``jobs`` None: a batch whose reads did not end by their deadline. The mover
        probes the sources they read and cuts the silent ones, so that the next read naming one is refused at once
        instead of hanging for another deadline (here: the thread that posts, not the scheduler's)."""
        group = batch.group
        if jobs is None:
            try:
                cut = self.mover.read_ended(group)
            except Exception:
                log.exception("ATRIUM_SGL P stage %d: probing the sources of a read that did not end",
                              self.stage.stage)
                return
            self.lstats["reads_ended"] += 1
            self.lstats["sources_cut"] += len(cut)
            if cut:
                log.error("ATRIUM_SGL P stage %d: a read did not end; cut off from %s", self.stage.stage, cut)
            return
        ns = time.perf_counter_ns
        t0, first = ns(), []

        def step(posted: int) -> None:
            if posted and not first:
                first.append(ns())
            batch.step(posted)

        if self.land:  # (its reads carry their request's index: a failed one fails that request only)
            group.req_of = {rid: k for k, rid in enumerate(jobs)}
        try:
            reads = []
            fa = () if self.groups is None else (self.groups[0],)  # (FA pages: the FA buffers only)
            for rid, (plan, dev, n, ids, *win) in jobs.items():
                dst = ids.get()
                covered = 0
                for src in plan.sources:
                    lo, hi = max(src.a, dev), min(src.b, dev + n)
                    if lo >= hi:
                        continue
                    reads.append((rid, sub_source(src, lo, hi), dst[lo - dev: hi - dev], *fa))
                    covered += hi - lo
                if covered != n:
                    raise RuntimeError(f"{rid}: plan v{plan.version} sources cover {covered} of pages "
                                       f"[{dev}, {dev + n})")
                if win and self.groups[1]:  # (its snapshot checked at load; a stage without window layers reads none)
                    wdst = win[0].get()
                    reads.append((rid, plan.window(dev + n, len(wdst)), wdst, self.groups[1]))
            if self.check is not None:
                self.check.planned(reads)
            reads = self.tier.local(reads)
            t1 = ns()
            batch.step(0)
            self.lstats["read_bytes"] += load_batch(self.mover, reads, group, self.counter.order, step)
            group.arm()
            self.lstats["ids_wait_us"] += (t1 - t0) // 1000
            self.lstats["post_first_us"] += ((first[0] if first else ns()) - t1) // 1000
            self.lstats["post_us"] += (ns() - t1) // 1000
        except Exception as e:
            log.exception("ATRIUM_SGL P stage %d: load batch failed", self.stage.stage)
            self.lstats["load_thread_errors"] += 1
            batch.error = repr(e)
            try:
                group.cancel()
            except Exception as ce:  # noqa: BLE001 - the worker keeps the batch; nothing loads from now on
                batch.fatal_error = f"its group could not be cancelled: {ce!r}"
                self.failure = f"load batch not cancelled ({ce!r}) after {e!r}"
                self.lstats["fatal"] += 1
                log.critical("ATRIUM_SGL P stage %d: %s: reads of it may still run; this stage loads nothing from "
                             "now on (every request computes)", self.stage.stage, self.failure)
        finally:
            batch.armed.set()
            batch.note(batch.posted)
        if batch.epoch is not None:
            batch.epoch.run(self.mover, group, self.counter.finish_timeout_s)

    def finish(self, index: int) -> bool:
        rids = self.batches.get(index, ())
        ok = super().finish(index)
        for rid in rids:
            self.tier.unmark(rid)
        return ok

    def cancel(self, rid: str) -> bool:
        ok = super().cancel(rid)
        self.tier.unmark(rid)
        return ok

    def forget(self, rid: str) -> None:
        super().forget(rid)
        self.tier.unmark(rid)

    def reset(self) -> None:
        try:
            super().reset()
        finally:
            self.tier.reset()

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.tier.close()
