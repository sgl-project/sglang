# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode rank's demotions (a mixin of ``mover.SglMover``), reported by ``poll`` either way:

- into its own host arena with the copy engine, through the shared mover's copy pacer (``atrium.mover.pacer``:
  ``ATRIUM_SGL_HOST_COPY_SLICE_MIB``, default 64 MiB slices, one in flight; no faster than ``ATRIUM_SGL_HOST_COPY_GBS``
  GB/s when set); with ``ATRIUM_SGL_HOST_COPY_GATHER=1`` through the page gather (``atrium.mover.pagegather``: a batch
  in four driver calls instead of a range per page and buffer), a job the gather fails on going out as ranges;
- into a host daemon's arena with one-sided NIXL WRITEs from its HBM pages (one row per buffer and run), in slices
  (``ATRIUM_SGL_NIC_DEMOTE_SLICE_MIB``, 32) no faster than ``ATRIUM_SGL_NIC_DEMOTE_GBS`` GB/s per rank (0: as fast as
  the NIC goes, one transfer), driven by ``poll`` (the pool thread's rounds); the time-out
  (``ATRIUM_SGL_NIC_DEMOTE_TIMEOUT_S``, 60) is time without progress of the job being written. With
  ``ATRIUM_SGL_NIC_WRITE_AGENT=1`` the WRITEs go out on an agent of their own (the pool registered once more), not on
  the one the reads and the notify thread use.

A demotion whose transfers are still running when it is given up (the NIC time-out without progress, or past the
service's ``move_deadline_s`` from READY, either kind) is not released under them: ``poll`` reports it ``"hung"`` (the
rank answers DONE hung: the service fails the move for its source and keeps its destination reserved), then
``"ended"`` once its transfers ended (DONE ended: the destination is free). Its remaining slices are not posted. A
slice whose post failed after NIXL took it (``UnquietWrite``: rows of it may still land) stays in flight for good: its
demotion is reported hung and never ended, so its destination stays out of use while the process lives.

Ownership: a demotion is registered (``_jobs``; a WRITE slice in ``_nic_inflight``) before anything of it is submitted
or posted, and everything that can fail (its rows, its byte counts) is computed before that, so a failure ends a
demotion only when nothing of it runs; after the submission only statistics follow, and a failure in them is dropped.
``poll`` settles each entry on its own (``_settle``): one that fails to settle stays registered for the next round.
A load's READ follows the same rule: its entry is reserved in its notify group before the post and given its handle
right after (``loads``; ``NotifyGroup.reserve`` / ``bind``).

With metrics on (ATRIUM_METRICS >= 1) every finished demotion is a transfer row of the process recorder (``_record``):
into its own arena under the page gather's path (``pagegather.METRICS_PATH``, through the gather or as ranges), into a
daemon's arena ``nic_write``; reason ``demote``. Off, that is one ``is not None`` per finished demotion."""

import collections
import contextlib
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from atrium.mover.nic import UnquietWrite
from atrium.mover.slots import extents, merge_runs

from .loads import ARENA_SHIFT, group_positions, host_mem
from .rankstate import OWNER_BOOT_FIELD
from .settings import DemotionSettings

_UNSET = object()


class NicJob:
    """A demotion over the NIC: rows (local address, remote address, bytes) posted slice by slice by ``_nic_pump``."""

    __slots__ = ("la", "ra", "nb", "slices", "next", "inflight", "error", "t_done", "peer", "name", "rbounds",
                 "deadline", "started", "mapping", "kept", "gens", "gens_posted", "rmem")

    def running(self) -> bool:
        """Transfers of it are still in flight."""
        return self.inflight > 0

    def done(self) -> bool:
        return self.t_done is not None


def slice_rows(la: np.ndarray, ra: np.ndarray, nb: np.ndarray, slice_bytes: int):
    """Rows cut so none is longer than ``slice_bytes``, and the row ranges [(a, b)] of slices of consecutive rows that
    start within the same ``slice_bytes`` of the running total (each under two slices long)."""
    s = int(slice_bytes)
    if s <= 0 or not nb.size:
        return la, ra, nb, [(0, int(nb.size))] if nb.size else []
    k = -(-nb // s)
    idx = np.repeat(np.arange(nb.size), k)
    off = (np.arange(idx.size) - np.repeat(np.cumsum(k) - k, k)) * s
    la, ra, nb = la[idx] + off, ra[idx] + off, np.minimum(s, nb[idx] - off)
    gid = (np.cumsum(nb) - nb) // s
    edges = np.concatenate(([0], np.flatnonzero(np.diff(gid)) + 1, [nb.size]))
    return la, ra, nb, [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


class Demotions:
    """The demotions of ``SglMover``."""

    def _init_demotions(self) -> None:
        self._jobs: List[Sequence] = []  # (token, PacedJob | NicJob | None, nbytes, t_issue, err)
        self._source_pages = {}  # token -> local source pages, from registration until quiet
        self._source_counts = {}  # layer group -> per-page copy counts (its own page ids), from its first copy
        self._source_version = 0
        self._polling = ()  # validated exports: owners temporarily taken out of _jobs by poll
        self._closing = False
        #: demotions over the NIC: bytes/s cap per rank (0: none), slice bytes, time-out without progress
        self.nic_rate = DemotionSettings.read("nic_demote_gbs") * 1e9
        self.nic_slice = DemotionSettings.read("nic_demote_slice_mib") << 20
        self.nic_timeout_s = DemotionSettings.read("nic_demote_timeout_s")
        self._nic_q: collections.deque = collections.deque()  # NicJob in order, the first one being posted
        self._nic_inflight: List[tuple] = []  # (job, handle, bytes)
        self._nic_credit, self._nic_t = 0.0, time.monotonic()
        #: ATRIUM_SGL_NIC_DEMOTE_OVERLAP: a fully posted job leaves the queue, the next posts while its slices run
        self.nic_overlap = DemotionSettings.read("nic_demote_overlap")
        #: the last round left queued slices the bucket could pay for unposted (counted until the next round)
        self._nic_idle = False
        #: the service's deadline on a move's transfers (READY move_deadline_s; 0: none), and the demotions reported
        #: hung, by token, until their transfers end
        self.move_deadline_s = 0.0
        self._hung: set = set()
        #: demotions kept for good (a WRITE of it may still land), by token, once reported hung: the import each pins;
        #: they left ``_jobs`` (never settled again)
        self._kept: dict = {}
        #: the process recorder (looked up at the first finished demotion; None: metrics off), its ids, its error
        self._mx, self._mx_ids, self.mx_error = _UNSET, (), None

    def pacer(self):
        if self._pacer is None:
            from atrium.mover.pacer import CopyPacer

            mib = DemotionSettings.read("host_copy_slice_mib")
            # the rank's demotions into its own arena, and its hit-prefix landings' copies (genland, ahead of them),
            # copy no faster than this, on one clock across them (0: no cap; a value that is no rate, none either)
            gbs = DemotionSettings.read("host_copy_gbs")
            rate = max(1.0, gbs * 1e9) if 0 < gbs < float("inf") else 0.0
            self._pacer = CopyPacer(self.device, mib << 20, name=f"atrium-pacer-{self.device}", rate=rate)
        return self._pacer

    def own_slots(self, gslots, lg: int = 0) -> np.ndarray:
        """Positions in this rank's arena of global slots of layer group ``lg`` (a slot of another arena is
        refused)."""
        g = np.asarray(gslots, np.int64)
        idx = self.own_arena or 0
        if g.size and ((g >> ARENA_SHIFT) != idx).any():
            raise ValueError(f"host slots outside this rank's arena {idx}")
        return group_positions(g, self.arena["regions"], self.group_keys(lg), bool(self.arena.get("mirror")))

    def group_keys(self, lg: int) -> Optional[frozenset]:
        """The buffer keys of layer group ``lg`` (None: one group, every buffer)."""
        return frozenset(b.key for b in self.bufs if b.lg == lg) if self.grouped else None

    def group_slots(self, lg: int = 0) -> int:
        """Slots of layer group ``lg`` in this rank's arena."""
        return self.arena["group_slots"][lg] if "group_slots" in self.arena else self.arena["slots"]

    def demote_ranges(self, src_pages, dst_slots, lg: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = self.stores()
        return extents(st["host"], {lg: self.own_slots(dst_slots, lg)}, st["hbm"],
                       {lg: np.asarray(src_pages, np.int64)})

    def _remote_rows(self, idx: int, src_pages, dst_slots, lg: int = 0):
        """A demotion into arena ``idx`` of another process (a host daemon's): (remote agent, peer, registration
        edges, local addresses, remote addresses, bytes), one row per buffer and run."""
        peer = self.arenas.get(idx)
        if peer is None:
            raise KeyError(f"no arena {idx}")
        if peer not in self._peer_names and idx in self._arena_desc and self._arena_desc[idx].get("nic"):
            a = self._arena_desc[idx]
            self.connect(peer, {"arena": a, "nic": a["nic"], **(
                {OWNER_BOOT_FIELD: a[OWNER_BOOT_FIELD]} if OWNER_BOOT_FIELD in a else {})})
        name, d = (self._peer_names if self.wnic is None else self._wnames).get(peer), self.peers.get(peer)
        if name is None or d is None or d["host"] is None or self._nic_stuck:
            raise KeyError(f"not connected to arena {idx} of {peer}: "
                           f"{self._nic_stuck or self.unreachable.get(peer, '')}")
        bufs = [b for b in self.bufs if b.lg == lg]
        pos = group_positions(dst_slots, d["host"], self.group_keys(lg), d["host_mirror"])
        d0, s0, n = merge_runs(pos, np.asarray(src_pages, np.int64))
        la, ra, nb = [], [], []
        for b in bufs:
            rb = d["host"].get(b.key)
            if rb is None:
                raise KeyError(f"no buffer {b.key} in arena {idx}")
            if int(rb[1]) != b.page_bytes:
                raise ValueError(f"{b.key}: {b.page_bytes} B pages here, {rb[1]} in arena {idx}")
            la.append(b.base + s0 * b.page_bytes)
            ra.append(int(rb[0]) + d0 * b.page_bytes)
            nb.append(n * b.page_bytes)
        return (name, peer, d["host_bounds"], np.concatenate(la), np.concatenate(ra),
                np.concatenate(nb), d.get("mapping"))

    def _demote_remote(self, idx: int, src_pages, dst_slots, token, t: float, lg: int = 0, gens=None) -> None:
        name, peer, rbounds, la, ra, nb, mapping = self._remote_rows(idx, src_pages, dst_slots, lg)
        job = NicJob()
        job.mapping = mapping
        # (read_at_pick: the slots' new generations, written and completed before any of the data, _nic_pump)
        job.gens = None if gens is None else self.slot_gens.remote(self._arena_desc[idx].get("gens"), lg, dst_slots,
                                                                   gens)
        job.gens_posted = False
        job.la, job.ra, job.nb, job.slices = slice_rows(la, ra, nb, self.nic_slice if self.nic_rate > 0 else 0)
        job.next, job.inflight, job.error, job.t_done, job.started, job.kept = 0, 0, None, None, False, False
        job.peer, job.name, job.rbounds, job.deadline = peer, name, rbounds, t + self.nic_timeout_s
        job.rmem = host_mem(self.peers[peer])
        if job.rmem[0] == "VRAM":
            self.stats["device_arena_writes"] = self.stats.get("device_arena_writes", 0) + len(dst_slots)
        self._register_demotion((token, job, int(nb.sum()), t, None), src_pages, lg)
        self._nic_q.append(job)
        try:
            self._nic_pump()
        except Exception as exc:  # noqa: BLE001 - the job is registered: it fails itself, once its posts ended
            self._nic_fail(job, repr(exc))

    def _nic_fail(self, job: NicJob, why: str) -> None:
        if job.error is None:
            job.error = why
            self._peer_names.pop(job.peer, None)  # connected again at its next use
            self._wnames.pop(job.peer, None)
            d = self.peers.get(job.peer)
            if d is not None:
                d["md"] = None

    def _nic_pump(self) -> None:
        """One round of the NIC demotions: ended slices are collected, the next ones posted as the rate allows. A job
        ends when all its slices have (after an error: once none is in flight any more). The time-out is time without
        progress of the job being written: from its turn, a slice posted or a slice ended; a job waiting behind others
        does not time out."""
        now = time.monotonic()
        keep = []
        nic = self.wnic or self.nic
        for job, h, n in self._nic_inflight:
            st = nic.state(h)
            if st == "PROC":
                # no progress: given up, but not released under its transfer (a release is no abort: the WRITE
                # could land on slots the service gave to another move). Reported hung until it ends (module doc)
                if now > job.deadline:
                    self._nic_fail(job, f"NIXL WRITE to {job.peer}: no progress for {self.nic_timeout_s:g} s")
                keep.append((job, h, n))
                continue
            if st != "DONE":  # (ended in error: NIXL proves none of its rows quiet, so they may still land in the
                # arena; in flight for good, hung and never ended, as a post that failed so)
                self._unquiet(job, "demote_unquiet_polls", f"NIXL WRITE to {job.peer}: {st}")
                continue
            job.inflight -= 1
            job.deadline = now + self.nic_timeout_s
            if n < 0:  # (its generations' WRITE completed: its data may go now)
                job.gens = None
            if not job.inflight and job.t_done is None and (
                    job.error is not None and job not in self._nic_q
                    or self.nic_overlap and job.error is None and job.next >= len(job.slices)):
                # (a failed job, or with the overlap a fully posted one, left the queue with transfers running: ended)
                job.t_done = time.monotonic()
        self._nic_inflight = keep
        rate = self.nic_rate
        if rate > 0:
            self._nic_credit = min(self._nic_credit + rate * (now - self._nic_t), max(self.nic_slice, rate * 0.02))
        if self._nic_idle:
            self.stats["nic_idle_queued_us"] += round((now - self._nic_t) * 1e6)
        self._nic_t = now
        while self._nic_q:
            job = self._nic_q[0]
            if not job.started:
                job.started, job.deadline = True, now + self.nic_timeout_s
            if job.error is None and job.next < len(job.slices) and now > job.deadline:
                self._nic_fail(job, f"NIXL WRITE to {job.peer}: no progress for {self.nic_timeout_s:g} s")
            if job.error is not None or job.next >= len(job.slices):
                if job.inflight and job.error is None and not self.nic_overlap:
                    break  # (its last slices run: the next job waits its turn)
                # (a failed one leaves the queue at once, with the overlap a fully posted one too; each is done once
                # its own transfers are)
                self._nic_q.popleft()
                if not job.inflight:
                    job.t_done = time.monotonic()
                continue
            if self._nic_stuck:  # a connect timed out: no agent of this process posts again, queued work included
                self._nic_fail(job, f"NIXL WRITE to {job.peer}: the NIC agents are isolated ({self._nic_stuck})")
                continue
            if job.gens is not None:  # (read_at_pick: no data WRITE before the generations' WRITE completed)
                if not job.gens_posted:
                    self._post_gens(job, nic, now)
                break
            if rate > 0 and self._nic_credit <= 0:
                break
            a, b = job.slices[job.next]
            job.next += 1
            # in flight before it is posted (its handle once it is): what can fail comes before the post, and nothing
            # after it may end the job (module doc, "Ownership")
            n = int(job.nb[a:b].sum())
            ent = [job, None, n]
            self._nic_inflight.append(ent)
            job.inflight += 1
            deadline, credit = job.deadline, self._nic_credit
            job.deadline = now + self.nic_timeout_s
            if rate > 0:
                self._nic_credit -= n
            t_post = time.perf_counter()
            try:
                ent[1] = self.native_post(nic, "WRITE", (job.la[a:b], job.nb[a:b]), "VRAM", self.device, job.ra[a:b],
                                          job.rmem[0], job.name, job.rmem[1], job.rbounds, True)  # (hung: slot kept)
            except UnquietWrite as exc:  # rows of it may still land: in flight for good, so hung and never ended
                self._nic_inflight.pop()  # (the entry above: no handle to poll)
                self._unquiet(job, "demote_unquiet_posts", repr(exc))
                continue
            except Exception as exc:  # noqa: BLE001 - nothing of it went out: the job fails once the rest has ended
                self._nic_inflight.pop()  # (the entry above: nothing was added since)
                job.inflight -= 1
                job.deadline, self._nic_credit = deadline, credit
                self._nic_fail(job, repr(exc))
                continue
            with contextlib.suppress(Exception):  # (statistics only)
                self.stats["nic_post_us"] += int((time.perf_counter() - t_post) * 1e6)
                self.stats["nic_demote_xfers"] += 1
                self.stats["nic_demote_descs"] += b - a
        # (slices queued, unposted, that the bucket could pay for: a job behind one whose slices run, or one waiting for
        # its generations' WRITE)
        q = self._nic_q
        self._nic_idle = bool(q) and (rate <= 0 or self._nic_credit > 0) and (
            len(q) > 1 or q[0].next < len(q[0].slices))

    def _post_gens(self, job, nic, now: float) -> None:
        """A job's generations WRITE (read_at_pick), from the staging row: in flight as an entry of -1 bytes."""
        job.gens_posted = True
        self.slot_gens.fill(job.gens)
        self._nic_inflight.append([job, None, -1])
        job.inflight += 1
        job.deadline = now + self.nic_timeout_s
        try:
            self._nic_inflight[-1][1] = self.native_post(nic, "WRITE", (job.gens.la, job.gens.nb), "DRAM", 0,
                                                         job.gens.ra, "DRAM", job.name, 0, job.rbounds, True)
        except UnquietWrite as exc:  # (values of it may still land: harmless, the job fails before its data)
            self._nic_inflight.pop()
            self._unquiet(job, "demote_unquiet_posts", repr(exc))
        except Exception as exc:  # noqa: BLE001 - nothing of it went out: the job fails, no data was posted
            self._nic_inflight.pop()
            job.inflight -= 1
            self._nic_fail(job, repr(exc))

    def _unquiet(self, job, key: str, why: str) -> None:
        """Error path: a WRITE of ``job`` may still land (its post failed so, or its poll ended in error): the job is
        kept for good, counted once per demotion under ``key``; its sources go back to the engine."""
        if not job.kept:
            job.kept = True
            self._count(key)
        self._nic_fail(job, why)
        self._drop_sources(job)

    def _drop_sources(self, job) -> None:
        """A demotion whose destination is kept for good (a post that may have sent): its source pages go back to the
        engine now (no longer held for it); what of it may still read them lands only in that destination."""
        if self.epoch is None:
            return
        with self._lock:
            for ent in (*self._polling, *self._jobs):
                if ent[1] is job:
                    entry = self._source_pages.pop(ent[0], None)
                    if entry is not None:
                        self._source_counts_after(entry[1], -1, entry[0])
                    return

    def _register_demotion(self, entry, pages, lg: int = 0) -> None:
        with self._lock:
            if self.epoch is not None:
                if self._closing:
                    raise RuntimeError("demotion after mover close")
                source = np.array(pages, dtype=np.int64, copy=True)
                self._source_counts_after(source, 1, lg)
            try:
                if self.epoch is not None:
                    self._source_pages[entry[0]] = (lg, source)
                self._jobs.append(entry)
            except BaseException:
                self._source_pages.pop(entry[0], None)
                if self.epoch is not None:
                    self._source_counts_after(source, -1, lg)
                raise

    def _source_counts_after(self, pages, delta, lg: int = 0) -> None:
        # The mover lock serializes writers: add before posting, subtract only after quiet.
        counts = self._source_counts.get(lg)
        if counts is None:  # (a window pool has its own, smaller page ids)
            n = min((b.num_pages for b in self.bufs if getattr(b, "lg", 0) == lg), default=self.num_pages)
            counts = self._source_counts[lg] = np.zeros(n, np.int64)
        np.add.at(counts, pages, delta)
        self._source_version += 1

    def write_sources(self, pages: np.ndarray, lg: int = 0) -> np.ndarray:
        counts = self._source_counts.get(lg)
        return np.zeros(len(pages), bool) if counts is None else counts[pages] > 0

    def demote(self, src_pages, dst_slots, token, epochs=None, lg: int = 0, gens=None) -> None:
        """Copy this rank's HBM pages into host slots (``dst_slots``: global slots, all of one arena): into its own
        arena with the copy engine (paced), into another process's arena with a NIXL WRITE (module doc); ``poll``
        reports it either way. ``lg``: the layer group whose page ids and slots these are (1: a window snapshot).
        ``gens`` (read_at_pick): the slots' new generations, visible before any of the data (slotgens.py)."""
        t = time.monotonic()
        ent = None
        try:
            g = np.asarray(dst_slots, np.int64)
            idx = int(g[0] >> ARENA_SHIFT) if g.size else (self.own_arena or 0)
            if g.size and ((g >> ARENA_SHIFT) != idx).any():
                raise ValueError("host slots of several arenas in one demotion")
            if idx != (self.own_arena or 0) or self.arena is None:
                return self._demote_remote(idx, src_pages, g, token, t, lg, gens)
            if self.gather is not None:
                pages, pos = np.asarray(src_pages, np.int64), self.own_slots(g)
                if pages.size != pos.size or (pages.size and (
                        pages.min() < 0 or pages.max() >= min(b.num_pages for b in self.bufs)
                        or pos.min() < 0 or pos.max() >= self.arena["slots"])):
                    raise ValueError("demotion outside the pool or the arena")
            # registered before the copy is submitted (a failure up to the submission submits nothing; ``poll``
            # reports an entry without a job as failed), and given its job once submitted
            pending = [token, None, 0, t, None]
            self._register_demotion(pending, src_pages, lg)
            ent = pending
            if gens is not None:  # (stores completed, then the copy is submitted below)
                self.slot_gens.own_store(lg, g, gens)
            if self.gather is not None:
                nbytes = int(pages.size) * self.page_bytes
                job = self.pacer().submit_pages(self.gather, pages, pos,
                                                lambda: self.demote_ranges(src_pages, dst_slots))
            else:
                da, sa, nb = self.demote_ranges(src_pages, dst_slots, lg)
                nbytes = int(nb.sum())
                job = self.pacer().submit(da, sa, nb)
            ent[1], ent[2] = job, nbytes
        except Exception as exc:  # noqa: BLE001 - reported as a failed move
            if ent is not None:
                ent[4] = repr(exc)
            else:
                with self._lock:
                    self._jobs.append((token, None, 0, t, repr(exc)))

    def poll(self) -> List[tuple]:
        """Finished demotions: [(token, ok, nbytes, t_issue, t_done)]. Also one pass of the notify hub's Python
        poller when it has groups (the pool thread calls this every round)."""
        if self._hub is not None and self._hub._py:
            self._hub.py_poll()
        scheduler_owned = self._hub is not None and getattr(self._hub, "scheduler_owned", False)
        if scheduler_owned:
            self._hub.reap_round()  # the pool returns retired ranges; the scheduler only takes its published returns
        if self._nic_q or self._nic_inflight:
            self._nic_pump()
        if self._peer_handles.retiring or self._pending_peers or self._drains:
            if self._hub is not None and not scheduler_owned:
                self._hub.reap()
            self._peer_handles.reap()
            if self._drains:  # (a failed transfer or new metadata: nicdrain.py)
                self._drain_round()
            self._retry_peers()
        out, keep = [], []
        with self._lock:
            if self.epoch is not None:
                jobs = self._polling + self._jobs if self._polling else self._jobs
                self._polling, self._jobs = jobs, []
            else:
                jobs, self._jobs = self._jobs, []
        for ent in jobs:
            try:
                if not self._settle(ent, out):
                    keep.append(ent)
                else:
                    if self.epoch is not None:
                        with self._lock:
                            entry = self._source_pages.pop(ent[0], None)
                            if entry is not None:
                                self._source_counts_after(entry[1], -1, entry[0])
            except Exception as exc:  # noqa: BLE001 - not settled: it stays the poller's, tried again next round
                keep.append(ent)
                self.last_error = repr(exc)
        if self.epoch is not None:
            with self._lock:
                self._jobs = keep + self._jobs
                self._polling = ()
        elif keep:
            with self._lock:
                self._jobs = keep + self._jobs
        return out

    def _settle(self, ent, out: list) -> bool:
        """One registered demotion at a poll: its report into ``out`` ("hung" while it still runs; ok, failed, or
        "ended" after "hung", once done), and whether it is settled (it leaves ``_jobs``). A report and the state that
        records it (``_hung``) change together, so a failure leaves the entry as it was (``poll`` keeps it)."""
        token, job, nbytes, t, err = ent
        if job is None:  # (nothing of it was submitted)
            out.append((token, False, 0, t, time.monotonic()))
            self.last_error = err
            self._count("demote_errors")
            return True
        if not job.done():
            if token not in self._hung and self._given_up(job, t):
                self._hung.add(token)
                try:
                    out.append((token, "hung", nbytes, t, time.monotonic()))
                except BaseException:
                    self._hung.discard(token)  # (not reported: reported hung at a later round)
                    raise
                self._count("demote_hung")
            if getattr(job, "kept", False) and token in self._hung:  # (reported hung: never ends, never polled again)
                self._hung.discard(token)
                if job.mapping is not None:
                    job.mapping.kept = True  # (its import stays open; PeerHandles.reap stops looking at it)
                self._kept[token] = job.mapping
                return True
            return False
        if isinstance(job, NicJob):
            job.mapping = None
        if token in self._hung:  # its transfers ended: its destination is free
            out.append((token, "ended", nbytes, t, job.t_done))
            self._hung.discard(token)  # (removing allocates nothing)
            self._count("demote_hung_ended")
            return True
        ok = job.error is None
        out.append((token, ok, nbytes, t, job.t_done))
        if not ok:
            self.last_error = job.error
        self._count_done(job, ok, nbytes, t)
        return True

    def _count(self, key: str) -> None:
        with contextlib.suppress(Exception):  # (statistics only: they never decide what poll reports)
            self.stats[key] += 1

    def _count_done(self, job, ok: bool, nbytes: int, t: float) -> None:
        """The statistics of a finished demotion (and its metrics record). Statistics only: a failure in them is
        dropped, so it cannot lose another demotion of the same poll (module doc, "Ownership")."""
        with contextlib.suppress(Exception):
            self.stats["demotes" if ok else "demote_errors"] += 1
            if ok:
                self.stats["demote_bytes"] += nbytes
                if isinstance(job, NicJob):
                    self.stats["nic_demotes"] += 1
                    self.stats["nic_demote_bytes"] += nbytes
            if self._mx is not None:
                self._record(job, ok, nbytes, t)

    def _given_up(self, job, t: float) -> bool:
        """A demotion not done yet that is given up while transfers of it run: a NIC job that failed with slices in
        flight, or any demotion past the service's move_deadline_s (a NIC job then posts no more slices)."""
        if isinstance(job, NicJob):
            if job.error is None and self.move_deadline_s > 0 and time.monotonic() - t > self.move_deadline_s:
                self._nic_fail(job, f"NIXL WRITE to {job.peer}: past the move deadline ({self.move_deadline_s:g} s)")
            return job.error is not None and job.running()
        return self.move_deadline_s > 0 and time.monotonic() - t > self.move_deadline_s

    def _record(self, job, ok: bool, nbytes: int, t: float) -> None:
        """A finished demotion as a transfer row (module doc); the recorder is looked up, and this rank's GPU
        registered, once. An error in the recorder ends the recording (``mx_error``), never the demotions."""
        try:
            if self._mx is _UNSET:
                self._mx = None
                from atrium import metrics
                from atrium.metrics import schema as MS
                from atrium.mover.pagegather import METRICS_PATH

                rec = metrics.get()
                if rec is None:
                    return
                self._mx_ids = (rec.dev_id(self.name, "gpu", self.role), MS.PATHS.index(METRICS_PATH),
                                MS.PATHS.index("nic_write"), MS.REASONS.index("demote"))
                self._mx = rec
            gpu, own, nic, why = self._mx_ids
            remote = isinstance(job, NicJob)
            dst = self._mx.dev_id(f"host.{job.peer if remote else self.name}", "host", "none")
            self._mx.transfer(t, t, job.t_done, gpu, dst, nic if remote else own, why, getattr(job, "kind", 0),
                              int(nbytes), 1, gpu, None, int(ok))
        except Exception as exc:  # noqa: BLE001 - observability only
            self._mx, self.mx_error = None, repr(exc)

    def pending(self) -> int:
        with self._lock:
            return len(self._jobs) + len(self._polling)

    def own_copies_done(self, timeout_s: float) -> bool:
        """Every demotion into this rank's own arena (the copy pacer's jobs; not the NIC's) has completed, waited for
        ``timeout_s`` at most in all; ``poll`` then reports them."""
        t_end = time.monotonic() + timeout_s
        with self._lock:
            jobs = self._jobs if self.epoch is None else [*self._jobs, *self._polling]
            own = [job for _, job, *_ in jobs if job is not None and not isinstance(job, NicJob)]
        return all(job.wait(max(0.0, t_end - time.monotonic())) for job in own)

    def gather_stats(self) -> Optional[dict]:
        """The page gather so far (None: off): bytes through it, jobs that went out as ranges instead, GB/s of a
        scatter thread while it scatters, ms the GPU side waited for a staging block (the scatter is behind)."""
        if self.gather is None and not self.gather_why:
            return None
        c = self._pacer.stats if self._pacer is not None else {}
        ns = c.get("gather_scatter_ns", 0)
        return {"bytes": c.get("gather_bytes", 0), "jobs": c.get("gather_jobs", 0),
                "fallbacks": c.get("gather_fallbacks", 0),
                "scatter_gbs": round(c.get("gather_bytes", 0) / ns, 2) if ns else 0.0,
                "wait_ms": c.get("gather_wait_ns", 0) // 1_000_000, "off": self.gather_why}
