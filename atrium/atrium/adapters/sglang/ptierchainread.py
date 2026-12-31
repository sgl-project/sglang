# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reclaimable tier sources: local generations and direct peer epochs finish before the final request verdict."""

import dataclasses
import numpy as np

from atrium.service import protocol as P

from .tiercore import TierCore
from .notify import DONE
from .linker import sub_source
from .ptierread import LocalSource, PickCore
from .linker import covered


class ChainCore(PickCore, TierCore):
    chain_retry = True

    def __init__(self, *args, **kw):
        if not kw.get("land_thread", False):
            raise ValueError("ATRIUM_SGL_P_TIER_CHAIN requires ATRIUM_SGL_P_LAND_THREAD=1")
        if kw.get("native_post", False):
            raise ValueError("ATRIUM_SGL_P_TIER_CHAIN requires ATRIUM_SGL_P_NATIVE_POST=0 for source validation")
        self.chain_checks, self.unsafe_reads, self.peer_unquiet = None, [], {}
        super().__init__(*args, **kw)
        self.lstats.update(tier_peer_read_bytes=0, tier_peer_errors=0, tier_peer_rejected=0, tier_peer_kept=0,
                           tier_read_failed=0, tier_read_failed_blocks=0,
                           peer_unquiet_reads=0, peer_unquiet_batches=0, peer_unquiet_wait_us=0,
                           peer_unquiet_wait_us_max=0)
        for kind in ("", "_local", "_peer", "_follower"):
            self.lstats["tier_read_stale" + kind] = self.lstats["tier_read_stale" + kind + "_blocks"] = 0
        self.stats.update(tier_fail_ordinary_lost=0, tier_fail_ordinary_lost_blocks=0)

    def load_requeued(self, rid):
        """The engine's existing void consensus has rejected the attempt on every PP stage.

        A scheduled forward cannot safely shorten its prefix after reading a bad suffix. Native releases that
        attempt and requeues it; the request stays ``used``, so its next lookup is a miss and it recomputes.
        """
        self.stats["load_requeued"] += 1
        self.rid_batch.pop(rid, None)
        self.fail_seen.discard(rid)
        self.tier.unmark(rid)

    def ordinary_prefix(self, rid):
        """Validated baseline bytes already in native request pages; never retain a DRAM lease for retry."""
        ent = self.rid_batch.get(rid)
        if ent is None:
            return 0
        b, k = ent
        if b.error is not None or b.fatal_error is not None or b.group.ordinary_failed(k):
            return 0
        plan, dev, n, *_ = b.group.chain_jobs[rid]
        prefix = dev
        for src in plan.sources:
            if src.a <= prefix < src.b and not self.tier.own(src) and getattr(src, "tier_members", None) is None:
                prefix = min(src.b, dev + n)
        return prefix * self.stage.page_size

    def remember_prefix(self, rid, attempt, prefix):
        ent = self.rid_batch.get(rid)
        if ent is not None:
            group = ent[0].group
            if getattr(group, "chain_prefix", None) is None:
                group.chain_prefix = {}
            group.chain_prefix[rid, attempt] = prefix

    def agreed_prefix(self, rid, attempt):
        """The all-stage prefix the release consensus brought back for this attempt (remembered only then), else 0."""
        entry = self.rid_batch.get(rid)
        saved = None if entry is None else getattr(entry[0].group, "chain_prefix", None)
        return 0 if saved is None else saved.get((rid, attempt), 0)

    def retry_picked(self, rid, prefix_tokens, expected):
        """Count only a real retry's scheduled hit; speculative lookups may run repeatedly while queued."""
        missing = max(0, expected - prefix_tokens) // self.stage.page_size
        if missing:
            self.stats["tier_fail_ordinary_lost"] += 1
            self.stats["tier_fail_ordinary_lost_blocks"] += missing

    def _tier_fail(self, batch, rid):
        self._failure(batch.group, rid)

    def _failure(self, group, rid):
        k = group.req_of[rid]
        if group._rpost is not None and group._rpost[k]:
            return
        self.lstats["tier_read_failed"] += 1
        plan, dev, n, *_ = group.chain_jobs[rid]
        self.lstats["tier_read_failed_blocks"] += sum(
            max(0, min(src.b, dev + n) - max(src.a, dev)) for src in plan.sources
            if self.tier.own(src) or getattr(src, "tier_members", None) is not None)
        group.fail_request(k)

    def _tier_stale(self, kind, blocks):
        for suffix in ("", "_" + kind, "_follower"):
            if suffix == "_follower" and not self.relay.stage:
                continue
            self.lstats["tier_read_stale" + suffix] += 1
            self.lstats["tier_read_stale" + suffix + "_blocks"] += blocks

    def _read_failed(self, group, k, why):
        """Failure consumption only: native flags already own the verdict; successful landings scan nothing."""
        rid = next(rid for rid, value in group.req_of.items() if value == k)
        self._failure(group, rid)
        if group.raw_status() & 0xFF != DONE and not group.quiet and any(getattr(src, "tier_members", None) is not None
                                   for src in group.chain_jobs[rid][0].sources):
            self._unquiet_begin(group, group)
        local = sum(h.record.changed_ranges for req, h in group.local_records if req == k)
        self.tier.stats["reclaim_took_reading"] += local
        if local:
            self.tier.lstats["tier_local_source_reused"] += 1
        if local or why == 2:
            kind = "local" if local else "peer"
            rows = [src for src in group.chain_jobs[rid][0].sources
                    if self.tier.own(src)] if kind == "local" else [
                       src for src in group.chain_jobs[rid][0].sources
                       if getattr(src, "tier_members", None) is not None]
            _, dev, n, *_ = group.chain_jobs[rid]
            self._tier_stale(kind, sum(max(0, min(src.b, dev + n) - max(src.a, dev)) for src in rows))

    def read_prep_failed(self, group, rid, error):
        """Failure path only: request ``rid``'s reads could not be prepared; it alone fails and recomputes."""
        group.fail_req(group.req_of[rid])
        self._complain("request_plan_errors", "cannot prepare the read of %s: %r", rid, error)

    def run_batch(self, batch, jobs):
        if jobs is None:
            return super().run_batch(batch, jobs)
        batch.group.chain_jobs = jobs  # retain this attempt's existing descriptors; failure recovery alone inspects them
        group = batch.group
        group.report_failure = self._read_failed
        group.req_of = {rid: k for k, rid in enumerate(jobs)}
        try:
            reads = []
            keys = () if self.groups is None else (self.groups[0],)
            for rid, (plan, dev, n, ids, *win) in jobs.items():
                try:
                    dst, covered = ids.get(), 0
                    sources = self.tier.mapped.pop(rid, plan.sources)
                    for src in sources:
                        lo, hi = max(src.a, dev), min(src.b, dev + n)
                        if lo >= hi:
                            continue
                        if getattr(src, "tier_members", None) is not None:
                            member = src.tier_members[self.relay.stage]
                            src = dataclasses.replace(src, peer=member["name"], src_pages=P.unpack(member["pages"]),
                                                      epochs={member["name"]: member["epoch"]})
                        reads.append((rid, src if src.kind == "local" else sub_source(src, lo, hi),
                                      dst[lo - dev:hi - dev], *keys))
                        covered += hi - lo
                    if covered != n:
                        raise RuntimeError("chain read plan does not cover its native destination")
                    if win and self.groups[1]:
                        pages = win[0].get()
                        reads.append((rid, plan.window(dev + n, len(pages)), pages, self.groups[1]))
                except Exception as error:  # (this request alone fails and recomputes; the rest of the batch reads)
                    while reads and reads[-1][0] == rid:
                        reads.pop()
                    self.read_prep_failed(group, rid, error)
            if self.check is not None:
                self.check.planned(reads)
            from .chainloads import post
            batch.step(0)
            self.lstats["read_bytes"] += post(self, reads, group, batch.step)
        except Exception as error:
            batch.error = repr(error)
            group.cancel()
            self.lstats["load_thread_errors"] += 1
        finally:
            batch.armed.set()
            batch.note(batch.posted)

    def _unquiet_begin(self, batch, group):
        if batch not in self.peer_unquiet:
            now = self.clock()
            self.peer_unquiet[batch] = [now, now, []]
            self.lstats["peer_unquiet_batches"] += 1
        self.peer_unquiet[batch][2].append(group)
        self.lstats["peer_unquiet_reads"] += 1

    def _unquiet_update(self, batch, finish=True):
        entry = self.peer_unquiet.get(batch)
        if entry is None:
            return
        now = self.clock() if entry[2] else entry[1]
        for group in list(entry[2]):
            if group.quiet:
                entry[2].remove(group)
        us = max(0, round((now - entry[0]) * 1e6))
        before = max(0, round((entry[1] - entry[0]) * 1e6))
        self.lstats["peer_unquiet_wait_us"] += us - before
        self.lstats["peer_unquiet_wait_us_max"] = max(self.lstats["peer_unquiet_wait_us_max"], us)
        entry[1] = now
        if finish and not entry[2]:
            del self.peer_unquiet[batch]

    def reap_peers(self):
        # Error-only CUDA enqueue uncertainty. No token is released until the already-owned stream proves quiet.
        for item in list(self.unsafe_reads):
            group, layer, stream = item
            if stream is not None and stream.query():
                group.local_ready(layer)
                self.unsafe_reads.remove(item)
        for batch in list(self.peer_unquiet):
            self._unquiet_update(batch)


class ChainReads:
    def cut(self, plan, dev, n):
        end = dev + covered(plan, dev, n)
        for src in plan.sources:
            lo, hi = max(src.a, dev), min(src.b, end)
            if self.own(src) and lo < hi:
                present = self.parked.prefix(src.tier_ranges, lo, hi)
                if present < hi:
                    end = present
        return max(0, end - dev)

    def unmark(self, rid):
        self.mapped.pop(rid, None)

    def resolve(self, rid, plan, dev, n):
        sources = None
        for i, src in enumerate(plan.sources):
            lo, hi = max(src.a, dev), min(src.b, dev + n)
            if self.own(src) and lo < hi:
                try:
                    pages = self.parked.map_source(src.tier_ranges, lo, hi)
                except KeyError:
                    return None
                if sources is None:
                    sources = list(plan.sources)
                sources[i] = LocalSource("local", src.loc, None, lo, hi, pages,
                                         source_generation=self.page_gen[pages])
        if sources is not None:
            self.mapped[rid] = sources
        return plan
