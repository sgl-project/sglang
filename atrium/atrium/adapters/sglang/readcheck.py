# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checksum mode of a prefill stage (``ATRIUM_SGL_CHECKSUM`` = N > 0: every N-th page of a prompt; 0, the default:
off): are the bytes a stage read back the bytes that were computed?

A prompt's KV is computed by the prefill stages (each its own layers), handed to decode by SGLang's own transfer,
maybe moved to a host arena by atrium's mover, and read back into the stage by the linker for a later request. Each
stage digests, at a request's release, the pages it computed and the pages it read back. A computed page gives its
block key's digest (a key computed again can differ in its last bits: every digest of a key is kept, at most
``ALTS``, the least recently seen out first: a read-back page that matches one refreshes it, so the copy a shared
prefix is read from keeps its computation's digest however often the prefix is computed again); a read-back page is
compared with the digests of its key. One equal to a digest that left that list (``EVICTED_PER_KEY``) is an older
computation of the key, counted and logged apart (``checksum_bad_evicted_alt``), not as bad. Decode never computes a
prompt's blocks, so a server is the only writer of the blocks its stages read; a read-back block whose key has no
digest yet waits for one (its writer's release can come after the reader's) for ``WAIT_S`` and then counts as unknown,
never as a match.

At the release (``RequestRetirer.release``, before the pages go back) the pages still hold what the request read and
computed: its forwards ended (their result was processed, or the pages were sent). The digest runs there on a stream
of its own and ends before the pages go back (``_settle``): with ``ATRIUM_SGL_P_READ_AHEAD`` the next owner's NIC
reads wait for no stream, so a digest queued behind the forwards already launched saw their bytes.
It is the other engine's digest too: two weighted
sums of a page's int32 words per buffer, mixed across the buffers into 64 bits. The sums and the page ids go to
pinned memory behind an event; the stage's check thread compares. Counted
per source kind (``checksum_*`` in the stage's stats line); a landing's check is logged, the first mismatches with
their page ids. Detection only: the request has used the bytes by then.

A hit prefix SGLang frees right after the forward (``SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE``: ``_release_hit_prefix``
gives [0, released) back at prefill complete; decode lands it from its source) may hold another request's KV by the
release. Its digest is taken at that free instead (``early``, the ``HIT_RELEASE`` hook: before any later allocation
can hand the pages on); the release digests [released, k) and checks both parts as one request.

``ATRIUM_SGL_CHECKSUM_CORRUPT`` = ``<stage>:<n>`` (a positive control, tests only): the n-th landing that stage checks
has one word of its first checked read-back page flipped, in place, before the digest."""

import collections
import logging
import queue
import time
from typing import Dict, Optional

import numpy as np

from atrium.mover.streams import make_stream
from atrium.service import protocol as P

from .arenamem import device_thread
from .rankstate import reuse_salt
from .settings import PrefillSettings

log = logging.getLogger("atrium.sglang.p")

#: the counters a checking stage's stats line always carries
STAT_KEYS = ("checksum_reqs", "checksum_landings", "checksum_pages", "checksum_match", "checksum_bad",
             "checksum_unknown", "checksum_written", "checksum_errors",
             *(f"checksum_{what}_{kind}" for what in ("pages", "bad", "unknown") for kind in ("gpu", "host")),
             "checksum_bad_evicted_alt", "checksum_bad_window_full", "checksum_alts_evicted")
ALTS = 16  # digests kept per block key (the least recently seen out first)
#: digests that left a key's ALTS, kept to tell a read of an older computation (not counted bad) from bytes never
#: computed for the key: at most EVICTED_PER_KEY per key (oldest out first) and EVICTED_MAX in all (~20 MB; the key
#: evicted from longest ago out first)
EVICTED_PER_KEY = 256
EVICTED_MAX = 1 << 18
SETTLE_S = 0.5  # how long a release waits for its digest
WAIT_S = 120.0  # how long a read-back page whose key has no digest yet waits for its writer's
KEYS_MAX = 1_000_000  # block keys kept per stage, oldest out first


def mix(sums: np.ndarray) -> np.ndarray:
    """(buffers, pages, 2) int64 sums -> one uint64 digest per page (the same mixing as the other engine's)."""
    d_all = np.asarray(sums).astype(np.uint64)
    acc = np.zeros(d_all.shape[1], np.uint64)
    with np.errstate(over="ignore"):
        for pi in range(d_all.shape[0]):
            d = d_all[pi]
            h = d[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ d[:, 1] ^ np.uint64(pi + 1) * np.uint64(0xBF58476D1CE4E5B9)
            acc = h if pi == 0 else (acc * np.uint64(1099511628211)) ^ h
    return acc


class TorchDigests:
    """The digests on this stage's GPU: the stage's KV buffers as int32 rows of a page (``mover.bufs``)."""

    def __init__(self, bufs, device: int, rows, stream, page_size: int, chunk_bytes: int = 64 << 20):
        import torch

        self.torch, self.rows, self.stream, self.ps, self.chunk_bytes = torch, rows, stream, int(page_size), chunk_bytes
        dev = torch.device("cuda", int(device))
        self.views = []
        for b in bufs:
            raw = torch.as_tensor(_Raw(b.base, b.page_bytes * b.num_pages), device=dev).view(b.num_pages, b.page_bytes)
            self.views.append(raw.view(torch.int32) if b.page_bytes % 4 == 0 else raw)
        self.weights: Dict[int, tuple] = {}

    @classmethod
    def own_stream(cls, mover, rows, page_size: int) -> "TorchDigests":
        import torch

        stream = make_stream(mover.device, torch_mod=torch)  # (TRTLLM_ATRIUM_OWN_STREAMS: its own, as the pacer's)
        return cls(mover.bufs, mover.device, rows, lambda: stream, page_size)

    def launch(self, row: int, k: int, every: int, flip: Optional[int], first: int = 0):
        """Queue the digest of pages [first, k) of request row ``row`` (every ``every``-th); ``flip``: a page id whose
        first word of the first buffer is flipped first. Returns (sums, page ids, end): pinned host tensors filled
        once ``end.query()``; ``end.us()`` is the digest's GPU time."""
        torch = self.torch
        # The page ids are read now, on the caller's (scheduler's) stream: SGLang frees the row after this hook and
        # its next owner's row write goes on that stream, which does not wait for this digest.
        cur, fwd = torch.cuda.current_stream(), self.stream()
        sel = (self.rows[row, first * self.ps: k * self.ps: self.ps * every] // self.ps).to(torch.int64)
        fwd.wait_stream(cur)
        sel.record_stream(fwd)
        return self._queue(sel, fwd, None if flip is None else (0, flip))

    def launch_pages(self, pages, flip=None):
        """``launch`` of page ids ``pages`` (a decode rank's landed pages: ``landcheck.py``), on this digest's own
        stream; ``flip``: (buffer, page id) whose first word is flipped first."""
        fwd = self.stream()
        with self.torch.cuda.stream(fwd):
            sel = self.torch.as_tensor(np.asarray(pages, np.int64)).to(self.views[0].device, non_blocking=True)
        return self._queue(sel, fwd, flip)

    def _queue(self, sel, fwd, flip):
        torch = self.torch
        with torch.cuda.stream(fwd):
            t0 = torch.cuda.Event(enable_timing=True)
            t0.record()
            if flip is not None:
                self.views[flip[0]][flip[1], 0:1].bitwise_xor_(1)
            out = []
            for view in self.views:
                w = view.shape[1]
                ww = self.weights.get(w)
                if ww is None:
                    ar = torch.arange(w, device=view.device, dtype=torch.int64)
                    ww = self.weights[w] = (ar % 1021 + 1, (ar * 7) % 509 + 1)
                step = max(1, self.chunk_bytes // max(1, w * 8))
                parts = []
                for i in range(0, sel.numel(), step):
                    x = view.index_select(0, sel[i: i + step]).to(torch.int64)
                    parts.append(torch.stack([(x * ww[0]).sum(1), (x * ww[1]).sum(1)], 1))
                out.append(parts[0] if len(parts) == 1 else torch.cat(parts))
            sums = torch.stack(out)
            host = torch.empty(sums.shape, dtype=torch.int64, pin_memory=True)
            host.copy_(sums, non_blocking=True)
            pages = torch.empty(sel.shape, dtype=torch.int64, pin_memory=True)
            pages.copy_(sel, non_blocking=True)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
        return host, pages, _Timed(t0, ev)


#: SGLang's free of a request's loaded hit prefix at prefill complete (builds with SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE)
HIT_RELEASE = "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin._release_hit_prefix"
#: its parameters the hook takes; optional (only hit-prefix builds have it): not in prefill.SIGNATURES
HIT_RELEASE_SIG = ("self", "req")


def around_hit_release(agent):
    """The ``HIT_RELEASE`` AROUND hook of the stage whose agent ``agent()`` returns: what SGLang freed is digested
    before the scheduler thread can allocate again (``ReadCheck.early``)."""

    def hook(orig, sched, req, *args, **kwargs):
        n = orig(sched, req, *args, **kwargs)
        a = agent()
        if n and a is not None and a.check is not None and a.sched is sched:
            a.check.early(req, n)
        return n

    return hook


class _Timed:
    """The digest's end (``query``) and its GPU time (``us``, once it ended)."""

    def __init__(self, t0, t1):
        self.t0, self.t1 = t0, t1

    def query(self) -> bool:
        return self.t1.query()

    def us(self) -> int:
        return int(self.t0.elapsed_time(self.t1) * 1e3)


class _Raw:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (int(nbytes),), "typestr": "|u1", "data": (int(ptr), False),
                                         "version": 3}


class ReadCheck:
    """One prefill stage's checksum mode. ``digests``: a ``TorchDigests`` (or a stand-in with its ``launch``);
    ``device``: the stage's CUDA ordinal, current on the check thread that queries the digests' events."""

    def __init__(self, stage: int, page_size: int, every: int, digests, corrupt=None, keys_max: int = KEYS_MAX,
                 clock=time.monotonic, start_thread: bool = True, device: Optional[int] = None,
                 log_written: Optional[bool] = None):
        self.stage, self.ps, self.every, self.digests, self.clock = stage, int(page_size), int(every), digests, clock
        # (ATRIUM_SGL_CHECKSUM_D) each digest recorded is logged by its block key: a decode rank's landed pages join it
        self.log_written = PrefillSettings.read("checksum_d") if log_written is None else log_written
        self.corrupt = corrupt if corrupt is not None and corrupt[0] == stage else None
        self.keys_max = keys_max
        self.reads: Dict[str, list] = {}  # rid -> [(a, b, dst page ids, Source)] of its batch (load thread)
        self.landed: Dict[str, bool] = {}  # rid -> its batch's verdict (scheduler thread, at finish)
        self.at_free: Dict[str, tuple] = {}  # rid -> (freed pages, digest part, flip) at its hit release (the same)
        self.known: Dict[bytes, tuple] = {}  # block key -> its digests (check thread)
        self.evicted: Dict[bytes, list] = {}  # block key -> digests that left its known ones, oldest first (the same)
        self.nevicted = 0
        self.waiting: Dict[bytes, list] = {}  # block key -> read-back pages waiting for its first digest
        self.nwaiting = 0  # (their count, for the scheduler thread's stats line)
        self.stats = collections.Counter(dict.fromkeys(STAT_KEYS, 0))  # (the check thread's)
        self.rstats = collections.Counter()  # (the scheduler thread's)
        self.nland = 0
        self.logged = self.logged_ev = 0
        self.q: "queue.Queue" = queue.Queue()
        self.thread = None
        if start_thread:
            self.thread = device_thread(self._run, device, "atrium-p-check")
            self.thread.start()

    # ---- load thread / scheduler thread ----
    def planned(self, reads) -> None:
        """A batch's reads (``LinkerCore.run_batch``): (rid, source run, destination page ids, ...)."""
        for rid, src, dst, *_ in reads:
            self.reads.setdefault(rid, []).append((int(src.a), int(src.b), dst, src))

    def requeued(self, rid: str) -> None:
        """Scheduler thread: ``rid``'s load failed and it computes again: digested at its release as computed."""
        self.reads.pop(rid, None)
        self.landed.pop(rid, None)
        self.at_free.pop(rid, None)

    def early(self, req, n: int) -> None:
        """Scheduler thread, right after SGLang freed [0, n) of the request's row (its loaded hit prefix, at prefill
        complete) and before any later allocation can hand those pages on: queue their digest now; the release
        digests the rest and checks both."""
        m = min(int(n), len(req.origin_input_ids)) // self.ps
        if m <= 0 or not req.kv.holds_kv or req.rid in self.at_free:
            return
        flip = self._flip(self.reads.get(req.rid))
        part = self._launch(req, 0, m, flip if flip is not None and flip[0] < m else None)
        if part is not None:
            self.at_free[req.rid] = (m, part, flip)
            self.rstats["checksum_early_pages"] += len(range(0, m, self.every))

    def release(self, req, aborted: bool = False) -> None:
        """Scheduler thread, before SGLang frees the request's pages: queue their digest. Not for a request whose
        landing failed or that was aborted (its pages may hold neither what was read nor what a forward wrote)."""
        rid = req.rid
        reads, ok = self.reads.pop(rid, None), self.landed.pop(rid, False)
        early = self.at_free.pop(rid, None)
        if reads and not ok:
            self.rstats["checksum_land_failed"] += 1
            return
        k = len(req.origin_input_ids) // self.ps
        if aborted or k <= 0 or not req.kv.holds_kv:
            self.rstats["checksum_not_digested"] += 1
            return
        # (pages SGLang freed before this release are not this request's any more: digested at the free or not at all)
        m = getattr(req.kv, "released_prefix_len", 0) // self.ps
        parts = []
        if early is not None:
            m, part, flip = early
            parts.append(part)
        else:
            flip = self._flip(reads)
            if m:
                self.rstats["checksum_released_undigested"] += len(range(0, min(m, k), self.every))
        part = self._launch(req, m, k, flip if flip is not None and flip[0] >= m else None)
        if part is None:
            return
        parts += [part] if part else []
        if not parts:
            self.rstats["checksum_not_digested"] += 1
            return
        if flip is not None and early is None and flip[0] < m:
            flip = None  # (its page was freed undigested: never flipped)
        self.q.put((rid, getattr(req, "bootstrap_room", None), req.origin_input_ids, k, reads, parts, flip,
                    getattr(req, "cache_salt", None)))

    def _flip(self, reads):
        """A landing's (position, page id) the positive control flips, or None; counts the landing."""
        if not reads:
            return None
        self.nland += 1
        if self.corrupt is None or self.nland != self.corrupt[1]:
            return None
        a, _, dst, _ = min(reads, key=lambda r: r[0])
        j = (-a) % self.every  # (the first checked position of that run)
        return (a + j, int(dst[j])) if j < len(dst) else None

    def _launch(self, req, first: int, k: int, flip):
        """Queue the digest of the request's checked pages in [first, k): (positions, host sums, page ids, end); ()
        when it has none; None when the launch failed (counted; the request is released as without the check)."""
        first += (-first) % self.every
        if first >= k:
            return ()
        t0 = time.perf_counter_ns()
        try:
            host, pages, ev = self.digests.launch(req.kv.req_pool_idx, k, self.every, None if flip is None else flip[1],
                                                  first=first)
        except Exception:  # noqa: BLE001 - a diagnosis: counted, the request is released as without it
            self.rstats["checksum_launch_errors"] += 1
            log.exception("ATRIUM_SGL P stage %d: checksum digest of %s failed", self.stage, req.rid)
            return None
        self._settle(ev, t0)
        self.rstats["checksum_launch_us"] += (time.perf_counter_ns() - t0) // 1000
        self.rstats["checksum_launches"] += 1
        if flip is not None:
            self.rstats["checksum_corrupted"] += 1
            log.warning("ATRIUM_SGL P stage %d: CHECKSUM_CORRUPT (test) flipped one word of page %d, position %d of "
                        "%s, before its digest", self.stage, flip[1], flip[0], req.rid)
        return range(first, k, self.every), host, pages, ev

    def _settle(self, ev, t0: int) -> None:
        """The digest ends before its pages go back; one still running after ``SETTLE_S`` is counted (its pages may be
        written under it: a mismatch of theirs proves nothing)."""
        while not ev.query():
            if time.perf_counter_ns() - t0 > SETTLE_S * 1e9:
                self.rstats["checksum_unsettled"] += 1
                return
            time.sleep(2e-5)

    def counters(self) -> dict:
        d = {**self.stats, **self.rstats}
        d["checksum_pending"] = self.q.qsize()
        d["checksum_waiting"] = self.nwaiting
        return d

    def close(self) -> None:
        if self.thread is not None:
            self.q.put(None)
            self.thread.join(timeout=5)
            self.thread = None

    # ---- check thread ----
    def _run(self) -> None:
        while (item := self.q.get()) is not None:
            self.step(item)

    def step(self, item) -> None:
        """One queued release, once its digests (the release's, and the hit release's before it) are done."""
        parts = item[5]
        for _, _, _, ev in parts:
            while not ev.query():
                time.sleep(5e-4)
        try:
            self.stats["checksum_gpu_us"] += sum(p[3].us() for p in parts)
            sums = np.concatenate([np.asarray(p[1]) for p in parts], axis=1)
            pages = np.concatenate([np.asarray(p[2]) for p in parts])
            self.check(*item[:5], sums, pages, item[6], item[7], [i for p in parts for i in p[0]])
        except Exception:  # noqa: BLE001 - a diagnosis: counted, the next release is checked
            self.stats["checksum_errors"] += 1
            log.exception("ATRIUM_SGL P stage %d: checksum check of %s failed", self.stage, item[0])

    def check(self, rid, room, tokens, k, reads, sums, pages, flip=None, salt=None, at=None) -> None:
        """Digests of the request's checked pages (``sums``: (buffers, pages, 2); ``pages``: their page ids; ``at``:
        their positions, every ``every``-th of [0, k) by default) against its read-back pages' block keys (its
        ``cache_salt``'s, as its admission's), and recorded for the pages it computed."""
        st, ps, every = self.stats, self.ps, self.every
        st["checksum_reqs"] += 1
        dg = mix(sums)
        keys = P.chain_keys(np.asarray(tokens[: k * ps], np.int64), ps, k, reuse_salt(salt))
        kb = len(keys) // k
        now = self.clock()
        read_at = {}
        for a, b, dst, src in reads or ():
            for i in range(a + (-a) % every, min(b, k), every):
                read_at[i] = (int(dst[i - a]), src)
        n = collections.Counter()
        bad, old, written = [], [], []
        for j, i in enumerate(range(0, k, every) if at is None else at):
            key, v = keys[i * kb: (i + 1) * kb], int(dg[j])
            r = read_at.get(i)
            if r is None:
                self._add(key, v, now)
                st["checksum_written"] += 1
                written.append((i, key, v))
                continue
            dst, src = r
            if int(pages[j]) != dst:
                st["checksum_page_moved"] += 1
            st["checksum_pages"] += 1
            st[f"checksum_pages_{src.kind}"] += 1
            want = self.known.get(key)
            if want is None:
                self.waiting.setdefault(key, []).append((v, now, rid, i, dst, src))
                self.nwaiting += 1
                n["waiting"] += 1
            elif v in want:
                st["checksum_match"] += 1
                n["match"] += 1
                if want[-1] != v:  # (newest again: ALTS later computations of the key do not age out a copy in use)
                    self.known[key] = tuple(x for x in want if x != v) + (v,)
            elif v in self.evicted.get(key, ()):
                st["checksum_bad_evicted_alt"] += 1  # (an older computation of the key: not bad)
                old.append((i, dst, src, v, want))
            else:
                st["checksum_bad"] += 1
                st[f"checksum_bad_{src.kind}"] += 1
                if len(want) >= ALTS:
                    st["checksum_bad_window_full"] += 1
                bad.append((i, dst, src, v, want))
        self._expire(now)
        if self.log_written and written:
            log.info("ATRIUM_SGL P stage %d checksum written rid=%s room=%s pos=%s keys=%s digests=%s", self.stage, rid,
                     room, ",".join(str(i) for i, _, _ in written), ",".join(key.hex() for _, key, _ in written),
                     ",".join(f"{v:x}" for _, _, v in written))
        if not reads:
            return
        st["checksum_landings"] += 1
        if flip is not None and any(x[0] == flip[0] for x in bad):
            st["checksum_corrupt_detected"] += 1
        log.info("ATRIUM_SGL P stage %d checksum rid=%s room=%s read=%d checked=%d match=%d bad=%d waiting=%d",
                 self.stage, rid, room, sum(min(b, k) - a for a, b, *_ in reads), len(read_at), n["match"], len(bad),
                 n["waiting"])
        if bad:
            self._mismatch(rid, room, bad, len(read_at))
        if old:
            self._evicted_alt(rid, room, old, len(read_at))

    def _add(self, key: bytes, v: int, now: float) -> None:
        cur = self.known.get(key)
        if cur is None:
            if len(self.known) >= self.keys_max:
                del self.known[next(iter(self.known))]
            self.known[key] = (v,)
        elif v not in cur:
            if len(cur) >= ALTS:
                self._evict(key, cur[0])
            self.known[key] = (cur + (v,))[-ALTS:]
            self.stats["checksum_alts"] += 1
        for w in self.waiting.pop(key, ()):  # read-back pages that came before this key's writer
            self.nwaiting -= 1
            v2, _, rid, i, dst, src = w
            if v2 in self.known[key]:
                self.stats["checksum_match"] += 1
                self.stats["checksum_late_match"] += 1
            elif v2 in self.evicted.get(key, ()):
                self.stats["checksum_bad_evicted_alt"] += 1
                self._evicted_alt(rid, None, [(i, dst, src, v2, self.known[key])], 1)
            else:
                self.stats["checksum_bad"] += 1
                self.stats[f"checksum_bad_{src.kind}"] += 1
                self._mismatch(rid, None, [(i, dst, src, v2, self.known[key])], 1)

    def _evict(self, key: bytes, v: int) -> None:
        """Digest ``v`` left ``key``'s known ones: kept apart, bounded (EVICTED_PER_KEY, EVICTED_MAX)."""
        self.stats["checksum_alts_evicted"] += 1
        ev = self.evicted.pop(key, None) or []
        ev.append(v)
        self.evicted[key] = ev  # (last: the total cap drops the key evicted from longest ago first)
        self.nevicted += 1
        if len(ev) > EVICTED_PER_KEY:
            del ev[0]
            self.nevicted -= 1
        while self.nevicted > EVICTED_MAX:
            self.nevicted -= len(self.evicted.pop(next(iter(self.evicted))))

    def _expire(self, now: float) -> None:
        for key in [key for key, ws in self.waiting.items() if now - ws[0][1] > WAIT_S]:
            ws = self.waiting.pop(key)
            self.nwaiting -= len(ws)
            self.stats["checksum_unknown"] += len(ws)
            for w in ws:
                self.stats[f"checksum_unknown_{w[5].kind}"] += 1

    def _evicted_alt(self, rid, room, old, checked) -> None:
        """Logged as ``_mismatch``: read-back pages holding a computation of their key older than its ALTS kept."""
        self.logged_ev += 1
        if self.logged_ev > 8 and self.logged_ev % 1024:
            return
        first = [f"(position {i}, page {dst}, from {src.kind} loc {src.loc} {src.peer or ''} page "
                 f"{int(src.src_pages[i - src.a])}, digest {v:#x})" for i, dst, src, v, _ in old[:3]]
        log.warning("ATRIUM_SGL P stage %d: CHECKSUM EVICTED-ALT rid=%s room=%s: %d of %d checked read-back pages hold "
                    "an older computation of their key (its digest left the %d kept; not counted bad); first %s (#%d)",
                    self.stage, rid, room, len(old), checked, ALTS, "; ".join(first), self.logged_ev)

    def _mismatch(self, rid, room, bad, checked) -> None:
        """Logged for the first 8 requests, then every 1024th."""
        self.logged += 1
        if self.logged > 8 and self.logged % 1024:
            return
        first = [f"(position {i}, page {dst}, from {src.kind} loc {src.loc} {src.peer or ''} page "
                 f"{int(src.src_pages[i - src.a])}, digest {v:#x}, known {[hex(x) for x in want]})"
                 for i, dst, src, v, want in bad[:3]]
        log.error("ATRIUM_SGL P stage %d: CHECKSUM MISMATCH rid=%s room=%s: %d of %d checked read-back pages differ "
                  "from what this server computed; first %s (#%d)", self.stage, rid, room, len(bad), checked,
                  "; ".join(first), self.logged)
