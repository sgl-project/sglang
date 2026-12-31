# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill stage's layer counter (SGLang's ``LayerWiseLoadCounter`` surface) over one notify group per load batch:
the forward's per-layer waits, and the end of a batch's reads (``linker.py``, module doc)."""

import collections
import threading
import time
from typing import Callable, Dict, Optional

from .schedpost import DeferredLogger, Signal

log = DeferredLogger("atrium.sglang.p")


class _Batch:
    __slots__ = ("group", "armed", "error", "waited", "posted", "cv", "abandon", "fatal_error", "epoch", "index",
                 "refs", "jobs", "t0_ev", "want", "t_want", "native", "ap", "keep", "peers", "words", "copies",
                 "pick_ns", "mailbox", "grants", "picks", "grant_trace")

    def __init__(self, group, native=False):
        self.group = group
        self.armed = Signal() if native else threading.Event()
        self.error: Optional[str] = None
        #: its group could not be cancelled: reads of it may still run, nothing of this stage loads any more
        self.fatal_error: Optional[str] = None
        self.waited = -1  # highest pool layer whose wait is on the forward's stream
        self.posted = 0  # waits (in the counter's order) whose layers' reads are posted and sealed
        self.cv = threading.Condition()  # legacy wait surface; native batches never acquire it
        self.abandon = False  # the scheduler gave up waiting: the load thread stops posting and cancels the group
        self.epoch = None
        self.index = -1  # its counter index
        self.refs = ()  # ATRIUM_SGL_P_LAND_THREAD: (rid, the id its LANDED goes under) per request
        self.jobs = None  # ... and its requests' load jobs (load_failed counts a failed one's planned pages)
        #: timing on (``LayerCounter.new_event``): the event its start recorded on the forward's stream; the posted
        #: count a waiting scheduler wants (0: none waits) and when the load thread reached it (unblock_us)
        self.t0_ev, self.want, self.t_want = None, 0, 0
        #: ATRIUM_SGL_P_NATIVE_POST: posted by the native poster (``nativepost``), its job, what the job reads, the
        #: peers it reads, its readiness words and its page ids (``pageids.BatchCopies``: back once the batch ends)
        self.native, self.ap, self.keep, self.peers, self.words, self.copies = native, None, None, (), None, None
        #: ... with grant at pick: the mailbox kept through late callbacks, reads granted after its start, and refs
        #: whose PLAN is handed on by the pool thread (``Poster.grant``)
        self.mailbox, self.grants, self.picks = None, (), ()
        #: ATRIUM_SGL_P_GRANT_AT_PICK: the load thread's waits for its requests' PLANs, (from, to) perf_counter_ns
        self.pick_ns = None
        self.grant_trace = None

    def give_up(self) -> None:
        """The scheduler gives the batch up: the load thread stops posting it; the native poster, which alone
        closes a native batch's group, is stopped by cancelling the group (a claim of its status)."""
        self.abandon = True
        if self.native:
            self.group.cancel()

    def note(self, posted: int) -> None:
        """Load thread: ``posted`` layers are out (also called, unchanged, when the batch is armed or given up)."""
        if self.native:
            self.posted = posted
            return
        with self.cv:
            self.posted = posted
            if self.want and not self.t_want and (posted >= self.want or self.armed.is_set()):
                self.t_want = time.perf_counter_ns()
            self.cv.notify_all()

    def step(self, posted: int) -> None:
        """Load thread, between layers: ``note``, unless the scheduler gave the batch up."""
        if self.abandon:
            raise RuntimeError("given up by the scheduler: its reads were late")
        self.note(posted)


class LayerCounter:
    """SGLang's layer counter (num_layers, consumer_index, update_producer / set_consumer / wait_until) over one
    ``NotifyGroup`` per batch. ``wait_until(k)`` covers pool layers 0..k: the eager forward asks layer by layer, a
    full-graph replay asks once for the last layer. The draft pool's buffers (last stage; its extend runs after the
    target forward and waits on nothing of its own) carry the stage's last layer in the adapter's layout, so they
    land and are waited for with it; a layout that gives buffers a layer no pool layer maps to has those waited for
    with the first wait of a batch. A group polled in Python, or a device without stream waits, is waited on the
    CPU."""

    def __init__(self, num_layers: int, make_group: Callable[[], object], current_stream: Callable[[], int],
                 notify_index=None, extra=(), finish_timeout_s: float = 60.0, arm_timeout_s: float = 30.0,
                 capturing: Callable[[], bool] = lambda: False, new_event: Optional[Callable[[], object]] = None):
        self.num_layers = num_layers
        self.make_group = make_group
        self.current_stream = current_stream
        self.capturing = capturing  # a graph being captured cannot hold a stream wait
        # GPU time the forward's stream spends in the waits (it counts as forward time in SGLang's own timers): a
        # timing event before and after each wait_until's waits, read once the stream is past them
        self.new_event = new_event
        self.timed = collections.deque()  # (before, after, the batch's start event or None) in stream order, unread
        self.spare = []
        self.start_spare = []
        self.notify_index = list(range(num_layers)) if notify_index is None else list(notify_index)
        self.extra = tuple(extra)
        self.order = [*self.extra, *self.notify_index]  # notify layers in the order their waits are enqueued
        self.finish_timeout_s = finish_timeout_s
        self.arm_timeout_s = arm_timeout_s
        self.producer_index = -1
        self.consumer_index = -1
        self.batches: Dict[int, _Batch] = {}
        #: batches whose reads may still write their pages (not quiet in time, or a cancel that raised): never
        #: released, their requests never reported landed (their leases stay)
        self.kept: Dict[int, _Batch] = {}
        self.gpu = True
        #: ATRIUM_SGL_P_LAND_THREAD: a failed group's flags wait for its quiet (``NotifyHub.quiet_release``); the
        #: CPU wait does the same, so a forward past its waits never shares the pages with a read
        self.quiet_wait = False
        self.stats = collections.Counter()
        self.native = False  # set at native-poster startup; native batches never use scheduler condition waits

    def update_producer(self, nreq: int = 0) -> int:
        """A new batch; ``nreq`` > 0: its group fails per request (``NotifyGroup``), for that many."""
        self.producer_index += 1
        b = self.batches[self.producer_index] = _Batch(self.make_group(nreq) if nreq else self.make_group(), self.native)
        b.index = self.producer_index
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def _late(self, b: _Batch, what: str) -> None:
        """The load thread is late. It alone adds transfers to the group, so it is asked to stop and cancel it: a
        cancel from here could leave a read it is posting outside the group, still writing once the group is quiet."""
        b.error = f"{what} not posted within {self.arm_timeout_s:.0f} s"
        log.error("ATRIUM_SGL P load batch: %s", b.error)
        b.give_up()
        if not b.armed.wait(self.arm_timeout_s):
            # its post may still return with a handle the group never gets: the batch is fatal (kept at its finish),
            # never cancelled under the load thread
            self.stats["load_thread_stuck"] += 1
            b.fatal_error = b.fatal_error or "the load thread did not return from posting its reads"
            log.critical("ATRIUM_SGL P load batch: the load thread is stuck in a post; the batch is fatal")

    def _armed(self, b: _Batch) -> None:
        if b.armed.is_set():
            return
        t0 = time.perf_counter_ns()
        if not b.armed.wait(self.arm_timeout_s):
            self._late(b, "reads")
        self._arm_waited(b, t0)

    def _posted(self, b: _Batch, n: int) -> None:
        """Until the reads of the batch's first ``n`` waits are posted (their layers sealed), or all of them are."""
        if b.posted >= n or b.armed.is_set():
            return
        t0 = time.perf_counter_ns()
        timed = self.new_event is not None
        with b.cv:
            if timed:
                b.want, b.t_want = n, 0
            ok = b.cv.wait_for(lambda: b.posted >= n or b.armed.is_set(), self.arm_timeout_s)
            if timed:
                b.want = 0
        if not ok:
            self._late(b, f"reads of {n} layers")
        self._arm_waited(b, t0)
        if timed and b.t_want:  # from the post that let it go on to this thread running again
            self.stats["unblock_us"] += (time.perf_counter_ns() - b.t_want) // 1000

    def _arm_waited(self, b: _Batch, t0: int) -> None:
        """The scheduler thread waited from ``t0`` for the load thread to post: counted, and with grant at pick the
        part of it the load thread spent waiting for PLANs (pick_arm_wait*)."""
        t1 = time.perf_counter_ns()
        st = self.stats
        st["arm_wait_us"] += (t1 - t0) // 1000
        st["arm_waits"] += 1
        if b.pick_ns:
            us = sum(max(0, min(t1, e) - max(t0, s)) for s, e in list(b.pick_ns)) // 1000
            if us:
                st["pick_arm_waits"] += 1
                st["pick_arm_wait_us"] += us
                st["pick_arm_wait_max_us"] = max(st["pick_arm_wait_max_us"], us)

    def wait_until(self, threshold: int) -> None:
        b = self.batches.get(self.consumer_index)
        if b is None or threshold <= b.waited:
            return
        if b.fatal_error is not None:  # (its flags may never be released: no wait goes on the stream)
            raise RuntimeError(f"load batch {self.consumer_index}: {b.fatal_error}")
        t0 = time.perf_counter_ns()
        self._wait(b, threshold)
        self.stats["wait_call_us"] += (time.perf_counter_ns() - t0) // 1000
        self.stats["wait_calls"] += 1

    def _wait(self, b: _Batch, threshold: int) -> None:
        g = b.group
        if not b.native:  # (the native poster needs no thread of this process: the waits go on the stream now)
            self._posted(b, len(self.extra) + threshold + 1)
        if b.fatal_error is not None:  # (it failed while the forward waited for its posting)
            raise RuntimeError(f"load batch {self.consumer_index}: {b.fatal_error}")
        if self.gpu and g.native and not self.capturing():
            try:
                stream = self.current_stream()
                pair = None
                if self.new_event is not None:
                    pair = self.spare.pop() if self.spare else (self.new_event(), self.new_event())
                    pair[0].record()
                if b.waited < 0:
                    for layer in self.extra:
                        g.wait_layer(stream, layer)
                for i in range(b.waited + 1, threshold + 1):
                    g.wait_layer(stream, self.notify_index[i])
                if pair is not None:
                    pair[1].record()
                    t0_ev = None
                    if b.t0_ev is not None:  # (the batch's first wait: gpu_starve_us)
                        t0_ev, b.t0_ev = b.t0_ev, None
                    self.timed.append((*pair, t0_ev))
                b.waited = threshold
                return
            except Exception:
                if b.native:
                    raise  # native posting refuses CPU waits; startup probes its stream memory operations
                log.exception("ATRIUM_SGL P: GPU layer wait failed; loads are waited on the CPU from now on")
                self.gpu = False
        if b.native:
            raise RuntimeError("native reads require uncaptured GPU stream waits")
        t0 = time.perf_counter_ns()
        if g.wait(self.finish_timeout_s) != "done" and self.quiet_wait:
            t_end = time.monotonic() + self.finish_timeout_s
            while not g.quiet and time.monotonic() < t_end:
                g.state()
                time.sleep(1e-3)
        b.waited = self.num_layers
        self.stats["cpu_wait_us"] += (time.perf_counter_ns() - t0) // 1000
        self.stats["cpu_waits"] += 1

    def mark_start(self, b: _Batch, stream) -> None:
        """Timing on: an event on the forward's stream (``stream``; None: the current one) at batch ``b``'s start. Up
        to its first wait the stream runs the forwards launched before (the event completes after them), the work
        ahead of the first layer (on a later pipeline stage also its wait for the stage before), and idles while that
        wait is not enqueued yet: gpu_starve_us."""
        ev = self.start_spare.pop() if self.start_spare else self.new_event()
        if stream is None:
            ev.record()
        else:
            ev.record(stream)
        b.t0_ev = ev

    def collect(self) -> None:
        """Add up the timed waits the forward's stream is past (scheduler thread; a query per pair, no sync).
        gpu_starve_us: per batch, from its start's event to its first wait (``mark_start``)."""
        timed = self.timed
        while timed and timed[0][1].query():
            before, after, t0_ev = timed.popleft()
            self.stats["gpu_wait_us"] += int(before.elapsed_time(after) * 1e3)
            self.stats["gpu_waits"] += 1
            self.spare.append((before, after))
            if t0_ev is not None:
                self.stats["gpu_starve_us"] += int(t0_ev.elapsed_time(before) * 1e3)
                self.stats["gpu_starves"] += 1
                self.start_spare.append(t0_ev)

    def finish(self, index: int) -> bool:
        """Wait for batch ``index``'s reads; True when all of them landed, False when they failed and nothing is
        writing the pages any more (SGLang frees them then). A batch whose reads may still write them (its group could
        not be cancelled, or did not go quiet in time) stays this counter's (``kept``) and finish raises: its pages
        must not go back to the pool."""
        self.collect()
        if index in self.kept:  # (kept by a reset or an earlier finish: released only once its reads are quiet)
            b = self.kept[index]
            if not b.group.quiet:
                raise RuntimeError(f"load batch {index}: {b.fatal_error}: still kept (its reads may still land)")
            del self.kept[index]
            self.batches.pop(index, None)
            return False
        b = self.batches.get(index)
        if b is None:
            return True
        self._armed(b)
        g = b.group
        if b.fatal_error is None:
            state = g.wait(self.finish_timeout_s)
            if state == "done" and b.error is None:
                del self.batches[index]
                return True
            if state == "pending":
                try:
                    state = g.cancel()
                except Exception as e:  # noqa: BLE001 - kept below
                    b.fatal_error = f"its group could not be cancelled: {e!r}"
        t_end = time.monotonic() + self.finish_timeout_s
        while not g.quiet and time.monotonic() < t_end:
            g.state()
            time.sleep(1e-3)
        if not g.quiet or not b.armed.is_set():
            self._keep(index, b, f"reads still in flight after {self.finish_timeout_s:.0f} s")
            raise RuntimeError(f"load batch {index}: {b.fatal_error}: its pages are kept (they may still be written)")
        del self.batches[index]
        return False

    def _keep(self, index: int, b: _Batch, why: str) -> None:
        """Batch ``index`` stays owned: its reads may still write its pages (nothing releases it but its quiet)."""
        b.fatal_error = b.fatal_error or why
        self.kept[index] = b
        self.stats["not_quiet"] += 1
        log.critical("ATRIUM_SGL P load batch %d: %s: kept, its pages and its sources' leases with it", index,
                     b.fatal_error)

    def reset(self) -> tuple:
        """SGLang's linker reset (a cache flush): every batch is given up as ``_late`` gives one up (the load thread,
        which alone adds reads to a group, stops posting and cancels it; a group is cancelled here only once the load
        thread is done with it) and waited for until its reads are quiet. A batch whose load thread did not come back
        from posting (a post may still return with a handle its group never gets), or whose reads are not quiet in
        time, is kept; so is one an earlier reset or finish kept and that is still not quiet. Returns (the indices
        given up, those kept). Indices keep growing across resets: a kept batch's index is never another's."""
        batches, self.batches = self.batches, {}
        self.consumer_index = -1
        for b in batches.values():
            b.give_up()  # (a batch still queued for the load thread is given up at its first step)
        t_end = time.monotonic() + self.arm_timeout_s
        for b in batches.values():
            if not b.armed.wait(max(0.0, t_end - time.monotonic())):
                self.stats["load_thread_stuck"] += 1
                b.fatal_error = b.fatal_error or "the load thread did not return from posting its reads"
                continue  # (never cancelled under the load thread)
            try:
                b.group.cancel()  # (no-op for a group that ended)
            except Exception as e:  # noqa: BLE001 - kept below
                b.fatal_error = b.fatal_error or f"its group could not be cancelled: {e!r}"
        t_end = time.monotonic() + self.finish_timeout_s
        given, kept = [], []
        for i, b in sorted({**self.kept, **batches}.items()):
            while b.armed.is_set() and not b.group.quiet and time.monotonic() < t_end:
                b.group.state()
                time.sleep(1e-3)
            if b.armed.is_set() and b.group.quiet:
                self.kept.pop(i, None)
                given.append(i)
            else:
                if i not in self.kept:
                    self._keep(i, b, f"reads still in flight {self.finish_timeout_s:.0f} s into a reset")
                kept.append(i)
        self.stats["reset_batches"] += len(given)
        return given, kept
