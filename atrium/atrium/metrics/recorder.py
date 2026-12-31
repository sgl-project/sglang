"""The recorder: near-zero-cost recording on the hot path, everything else on a background flusher thread.

Hot path (any thread, no locks, no formatting, no logging):
- ``add(table_id, row)`` / the typed helpers: append one tuple to the table's buffer (``list.append`` is atomic; the
  flusher takes rows with ``rows = buf[:n]; del buf[:n]``, so a concurrent append is never lost).
- ``count(cid, n)`` / ``hist(hid, v)``: increment preallocated int64 arrays (``array.array``, numpy-viewable) of the
  calling thread's shard (one shard per thread: no read-modify-write races, no locks). Histograms: fixed log buckets,
  4 per octave (bucket = bit_length << 2 | next two bits).

Flusher (every ``interval`` s, default 1): drains the buffers, derives the level-1 aggregates from the rows in
numpy (counters per miss reason / source tier / transfer reason / eviction rule, histograms of transfer time,
queueing, step time and DEP balance, the per-second link table), writes the tables its level keeps and the changed
counters / histogram buckets as compressed binary chunks (codec.py) to ``<dir>/<host>-<pid>.atm``.

Times: every helper takes ``t`` in seconds on the caller's clock (``time.monotonic()``, the directory's ``now``, or
simulated seconds); the flusher stores int64 ns. Each file's meta has the clock domain ("mono" or "sim") and a
(monotonic ns, wall ns) anchor; every flush adds a fresh anchor (cross-node alignment, drift).
"""
from __future__ import annotations

import array
import os
import socket
import sys
import threading
import time

import numpy as np

from . import codec, schema as S

NB = S.NB


class _Shard:
    __slots__ = ("c", "h", "hs")

    def __init__(self):
        self.c = array.array("q", bytes(8 * S.MAX_COUNTERS))
        self.h = array.array("q", bytes(8 * S.MAX_HISTS * NB))
        self.hs = array.array("d", bytes(8 * S.MAX_HISTS))


def _vbucket(v):
    """Vectorized histogram bucket of non-negative values (same buckets as schema.bucket for ints)."""
    v = np.asarray(v, dtype=np.float64)
    v = np.where(np.isfinite(v), v, 0.0)
    v = np.floor(np.maximum(v, 0.0))
    m, e = np.frexp(v)
    idx = (e.astype(np.int64) << 2) | np.floor((m - 0.5) * 8).astype(np.int64).clip(0, 3)
    return np.where(v >= 1, idx, 0).clip(0, NB - 1)


class Recorder:
    def __init__(self, level=1, out_dir=None, proc=None, role="", clock="mono", interval=1.0, meta=None,
                 compress=True, start_thread=True):
        self.level = int(level)
        self.out_dir = out_dir or os.environ.get("ATRIUM_METRICS_DIR") or os.path.join(os.getcwd(), "atrium_metrics")
        os.makedirs(self.out_dir, exist_ok=True)
        self.host = socket.gethostname()
        self.pid = os.getpid()
        self.proc = proc or os.environ.get("ATRIUM_METRICS_PROC") or f"{os.path.basename(sys.argv[0] or 'py')}"
        self.role = role
        self.clock = clock
        self.interval = float(interval)
        self.compress = compress
        self.path = os.path.join(self.out_dir, f"{self.host}-{self.pid}.atm")
        self._f = open(self.path, "ab")
        self.mono0, self.wall0 = time.monotonic_ns(), time.time_ns()
        self.meta = dict(meta or {})
        self._meta_dirty = True
        self._bufs = [[] for _ in S.TABLES]
        self._tl = threading.local()
        self._shards = []
        self.counter_names = list(S.COUNTERS)
        self._cid = dict(S.C)
        self.hist_defs = list(S.HISTS)
        self._hid = dict(S.H)
        self._last_c = np.zeros(S.MAX_COUNTERS, np.int64)
        self._last_h = np.zeros(S.MAX_HISTS * NB, np.int64)
        self._last_hs = np.zeros(S.MAX_HISTS, np.float64)
        self.devs = []  # device id -> [name, kind, role, node]
        self._devid = {}
        self.gen_ids = set()  # ids of gen GPUs (the flusher counts bytes read out of them)
        self._proc_last = None
        self.sim_t = None  # latest simulated time seen (clock "sim"): the time of counter / histogram rows
        self._flush_lock = threading.Lock()
        self._reg_lock = threading.Lock()  # (names are registered from several threads: one id per name)
        self._seq = 0
        self._closed = False
        self._stop = threading.Event()
        self.bytes_written = 0
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="atrium-metrics", daemon=True)
            self._thread.start()

    # ================================================================================ registration (not hot)
    # A name is registered under ``_reg_lock``: two threads registering names at once (a rank's pool thread and its
    # copy pacer, say) must not take the same id. A name already registered is a plain dict read.
    def counter_id(self, name):
        cid = self._cid.get(name)
        if cid is None:
            with self._reg_lock:
                cid = self._cid.get(name)
                if cid is None:
                    if len(self.counter_names) >= S.MAX_COUNTERS:
                        raise ValueError("too many metrics counters")
                    cid = len(self.counter_names)
                    self.counter_names.append(name)
                    self._cid[name] = cid
                    self._meta_dirty = True
        return cid

    def hist_id(self, name, unit=""):
        hid = self._hid.get(name)
        if hid is None:
            with self._reg_lock:
                hid = self._hid.get(name)
                if hid is None:
                    if len(self.hist_defs) >= S.MAX_HISTS:
                        raise ValueError("too many metrics histograms")
                    hid = len(self.hist_defs)
                    self.hist_defs.append((name, unit))
                    self._hid[name] = hid
                    self._meta_dirty = True
        return hid

    def dev_id(self, name, kind="", role="", node=-1):
        """Id of a device (GPU, host, server, ...) in this process's records; registers it on first use."""
        i = self._devid.get(name)
        if i is None:
            with self._reg_lock:
                i = self._devid.get(name)
                if i is None:
                    i = len(self.devs)
                    self.devs.append([name, kind, role, int(node) if node is not None else -1])
                    self._devid[name] = i
                    if kind == "gpu" and role == "gen":
                        self.gen_ids.add(i)
                    self._meta_dirty = True
        return i

    def update_meta(self, **kv):
        self.meta.update(kv)
        self._meta_dirty = True

    def set_clock(self, clock):
        self.clock = clock
        self._meta_dirty = True

    # ================================================================================ hot path
    def _shard(self):
        sh = _Shard()
        self._tl.sh = sh
        self._shards.append(sh)
        return sh

    def count(self, cid, n=1):
        try:
            sh = self._tl.sh
        except AttributeError:
            sh = self._shard()
        sh.c[cid] += n

    def set_count(self, cid, v):
        """Absolute value of a counter owned by one thread (e.g. a component's own cumulative counter)."""
        try:
            sh = self._tl.sh
        except AttributeError:
            sh = self._shard()
        sh.c[cid] = int(v)

    def hist(self, hid, v):
        try:
            sh = self._tl.sh
        except AttributeError:
            sh = self._shard()
        v = int(v)
        if v > 0:
            b = v.bit_length()
            sh.h[(hid << 8) | (b << 2) | ((v << 3 >> b) & 3)] += 1
        else:
            sh.h[hid << 8] += 1
        sh.hs[hid] += v

    def add(self, tid, row):
        self._bufs[tid].append(row)

    # typed helpers (positional; t = seconds on the caller's clock) --------------------------------------------
    def stage(self, t, req, stage, dev=-1, v=0, x=float("nan")):
        self._bufs[S.T_STAGE].append((t, req, stage, dev, v, x))

    def req_meta(self, t, req, isl, osl, session=None, reuse_blocks=-1, reuse_age_s=float("nan"), flags=0):
        self._bufs[S.T_REQ_META].append((t, req, isl, osl, session, reuse_blocks, reuse_age_s, flags))

    def transfer(self, t, t_start, t_end, src, dst, path, reason, kind, nbytes, ranges=1, initiator=-1, req=None,
                 ok=1):
        """One transfer (level 1: aggregated into links / counters / histograms; level 2: also kept as a row)."""
        self._bufs[S.T_TRANSFER].append((t, t_start, t_end, src, dst, path, reason, kind, nbytes, ranges,
                                         initiator, req, ok))

    def device(self, t, dev, total=float("nan"), fixed=float("nan"), kv_pool=float("nan")):
        """Inventory of a device (id from dev_id): total bytes, fixed (weights, activations, ...), KV pool."""
        self._bufs[S.T_DEVICE].append((t, dev, total, fixed, kv_pool))

    def evict(self, t, dev, kind, rule, nbytes, blocks, age_s, value, H, reason=-1, tier=-1, src=-1, room_dev=-1,
              every=1):
        self._bufs[S.T_EVICT].append((t, dev, kind, rule, nbytes, blocks, age_s, value, H, reason, tier, src,
                                      room_dev, every))

    def cands(self, row):
        """One candidate pool row (schema "cands", column order)."""
        self._bufs[S.T_CANDS].append(row)

    def regret(self, t, req, kind, rule, since_drop_s, age_at_drop_s, lost_blocks, recompute_ms):
        self._bufs[S.T_REGRET].append((t, req, kind, rule, since_drop_s, age_at_drop_s, lost_blocks, recompute_ms))

    def plan_move(self, t, src, dst, reason, kind, nbytes, age_s, value):
        self._bufs[S.T_PLAN_MOVE].append((t, src, dst, reason, kind, nbytes, age_s, value))

    def route(self, t, req, dev, cost, alt_min, alt_mean, alt_max, n_alt, load_s=float("nan")):
        self._bufs[S.T_ROUTE].append((t, req, dev, cost, alt_min, alt_mean, alt_max, n_alt, load_s))

    def step(self, t, dur_s, server, role, n_ranks, tok_max, tok_mean, pairs_max=float("nan"),
             pairs_mean=float("nan"), batch_max=float("nan"), batch_mean=float("nan"), kv_max=float("nan"),
             kv_mean=float("nan"), xfer_bytes=float("nan")):
        self._bufs[S.T_STEP].append((t, dur_s, server, role, n_ranks, tok_max, tok_mean, pairs_max, pairs_mean,
                                     batch_max, batch_mean, kv_max, kv_mean, xfer_bytes))

    def forecast(self, t, fkind, ref, predicted_s, actual_s):
        self._bufs[S.T_FORECAST].append((t, fkind, ref, predicted_s, actual_s, actual_s - predicted_s))

    # schema v2 --------------------------------------------------------------------------------------------------
    def clock_sample(self, t, offset_s, rtt_s):
        """One round trip with the service: its clock minus this one (s), and the round trip (s)."""
        self._bufs[S.T_CLOCK].append((t, offset_s, rtt_s))

    def why(self, t, dev, why, n):
        """Request-passes of one second held back for reason `why` (schema.WHY) on rank `dev`."""
        self._bufs[S.T_WHY_SEC].append((t, dev, why, n))

    def decode(self, t, req, dev, gen_tokens, steps, drafted, accepted, finish=-1, tool_call=-1):
        self._bufs[S.T_DECODE].append((t, req, dev, gen_tokens, steps, drafted, accepted, finish, tool_call))

    def invariant(self, t, dev, run, inv, pos):
        self._bufs[S.T_INVARIANT].append((t, dev, run, inv, pos))

    # ================================================================================ flusher
    def _run(self):
        while not self._stop.wait(self.interval):
            try:
                self.flush()
            except Exception as exc:  # noqa: BLE001 - metrics must never take the process down
                sys.stderr.write(f"[atrium-metrics] flush failed: {exc!r}\n")

    def note_time(self, t):
        """Latest time of the caller's clock (sim clock: counters and histograms are stamped with it)."""
        self.sim_t = t

    def _now_s(self):
        if self.clock == "sim":
            return self.sim_t if self.sim_t is not None else 0.0
        return time.monotonic()

    def _meta_chunk(self):
        m = {"meta": 1, "schema": S.table_defs(), "proc": self.proc, "role": self.role, "host": self.host,
             "pid": self.pid, "level": self.level, "clock": self.clock, "mono0_ns": self.mono0,
             "wall0_ns": self.wall0, "argv": sys.argv, "counters": self.counter_names,
             "hists": [list(h) for h in self.hist_defs], "devs": self.devs, "zstd": codec.HAVE_ZSTD,
             "env": {k: v for k, v in os.environ.items() if k.startswith(("ATRIUM_", "TRTLLM_ATRIUM"))},
             "extra": self.meta}
        return codec.chunk(codec.KIND_META, m)

    def flush(self):
        with self._flush_lock:
            if self._closed:
                return
            c0 = time.perf_counter_ns()
            out = []
            if self._meta_dirty:
                self._meta_dirty = False
                out.append(self._meta_chunk())
            self._seq += 1
            t_now = self._now_s()
            out.append(codec.chunk(codec.KIND_META, {"flush": self._seq, "mono_ns": time.monotonic_ns(),
                                                     "wall_ns": time.time_ns(), "t": t_now}))
            self._proc_row(t_now)
            for tid, name in enumerate(S.TABLE_NAMES):
                buf = self._bufs[tid]
                n = len(buf)
                if not n:
                    continue
                rows = buf[:n]
                del buf[:n]
                cols = list(zip(*rows))
                if len(cols) != len(S.COLS[name]):
                    continue  # malformed rows (a caller bug): dropped rather than corrupting the file
                derive = _DERIVE.get(name)
                if derive is not None:
                    out += derive(self, cols, t_now)
                if self.level >= S.TABLE_LEVEL.get(name, 1):
                    out.append(codec.table_chunk(name, S.COLS[name], S.TYPES[name], cols, columnar=True,
                                                 compress=self.compress))
            out += self._counter_chunks(t_now)
            if out:
                data = b"".join(out)
                self._f.write(data)
                self._f.flush()
                self.bytes_written += len(data)
            self.hist(S.H["metrics_flush_ns"], time.perf_counter_ns() - c0)

    def _proc_row(self, t_now):
        """This process's CPU over the last flush interval (all threads) and its resident set: the saturation of a
        single-threaded process (the directory service) shows as cpu_s / wall_s near 1."""
        cpu, wall = time.process_time(), time.perf_counter()
        last = self._proc_last
        self._proc_last = (cpu, wall)
        if last is None:
            return
        rss = float("nan")
        try:
            with open("/proc/self/statm") as f:
                rss = float(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
        self._bufs[S.T_PROC_SEC].append((t_now, cpu - last[0], wall - last[1], rss))

    def _counter_chunks(self, t_now):
        shards = list(self._shards)
        if not shards:
            return []
        c = np.zeros(S.MAX_COUNTERS, np.int64)
        h = np.zeros(S.MAX_HISTS * NB, np.int64)
        hs = np.zeros(S.MAX_HISTS, np.float64)
        for sh in shards:
            c += np.frombuffer(sh.c, dtype=np.int64)
            h += np.frombuffer(sh.h, dtype=np.int64)
            hs += np.frombuffer(sh.hs, dtype=np.float64)
        out = []
        ch = np.flatnonzero(c != self._last_c)
        if ch.size:
            out.append(codec.table_chunk("_counters", ("t", "cid", "value"), ("t", "i8", "i8"),
                                         [np.full(ch.size, t_now), ch, c[ch]], columnar=True))
            self._last_c[ch] = c[ch]
        dh = h - self._last_h
        hb = np.flatnonzero(dh)
        if hb.size:
            out.append(codec.table_chunk("_hists", ("t", "hid", "bucket", "count"), ("t", "i8", "i8", "i8"),
                                         [np.full(hb.size, t_now), hb >> 8, hb & (NB - 1), dh[hb]], columnar=True))
            self._last_h += dh
            hid = np.unique(hb >> 8)
            cnt = dh.reshape(S.MAX_HISTS, NB)[hid].sum(axis=1)
            out.append(codec.table_chunk("_hsums", ("t", "hid", "count", "sum"), ("t", "i8", "i8", "f8"),
                                         [np.full(hid.size, t_now), hid, cnt, hs[hid] - self._last_hs[hid]],
                                         columnar=True))
            self._last_hs[hid] = hs[hid]
        return out

    # level-1 aggregates of a flush's rows (run on the flusher thread, vectorized) --------------------------------
    def _bump(self, name, n):
        if n:
            self.count(self._cid[name], int(n))

    def _hist_many(self, hid, values):
        values = np.asarray(values, dtype=np.float64)
        if not values.size:
            return
        b = _vbucket(values)
        try:
            sh = self._tl.sh
        except AttributeError:
            sh = self._shard()
        a = np.frombuffer(sh.h, dtype=np.int64)
        np.add.at(a, (hid << 8) + b, 1)
        sh.hs[hid] += float(np.nansum(np.where(np.isfinite(values), values, 0.0)))

    def close(self):
        if self._closed:
            return
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10)
        self.flush()
        with self._flush_lock:
            self._closed = True
            self._f.close()


# ---------------------------------------------------------------------------------------------------- derivations
def _d_request(rec, cols, t_now):
    c = dict(zip(S.COLS["request"], cols))
    n = len(c["t"])
    rec._bump("requests", n)
    rec._bump("prompt_blocks", sum(c["n_blocks"]))
    rec._bump("matched_blocks", sum(c["matched"]))
    rec._bump("resumed_blocks", sum(c["resumed"]))
    miss = np.bincount(np.asarray(c["miss"], np.int64), minlength=len(S.MISS))
    for i, m in enumerate(S.MISS):
        rec._bump(f"miss_{m}", miss[i])
    for tname in S.TIERS:
        rec._bump(f"src_{tname}_blocks", sum(c[f"src_{tname}"]))
    age = np.asarray(c["prefix_age_s"], np.float64)
    rec._hist_many(S.H["prefix_age_ms"], age[np.isfinite(age)] * 1e3)
    ns = np.asarray(c["n_sources"], np.float64)
    res = np.asarray(c["resumed"], np.float64)
    rec._hist_many(S.H["load_sources"], ns[res > 0])
    return []


def _d_stage(rec, cols, t_now):
    c = dict(zip(S.COLS["stage"], cols))
    st = np.asarray(c["stage"], np.int64)
    x = np.asarray(c["x"], np.float64)
    sel = (st == S.ST_FIRST_TOKEN) & np.isfinite(x)  # x: TTFT (s) when the producer knows it
    rec._hist_many(S.H["ttft_ms"], x[sel] * 1e3)
    return []


def _d_transfer(rec, cols, t_now):
    c = dict(zip(S.COLS["transfer"], cols))
    t = np.asarray(c["t"], np.float64)
    t0 = np.asarray(c["t_start"], np.float64)
    t1 = np.asarray(c["t_end"], np.float64)
    nb = np.asarray(c["bytes"], np.float64)
    reason = np.asarray(c["reason"], np.int64)
    path = np.asarray(c["path"], np.int64)
    ok = np.asarray(c["ok"], np.int64) != 0
    for i, r in enumerate(S.REASONS):
        m = (reason == i) & ok
        if m.any():
            rec._bump(f"xfer_{r}_bytes", nb[m].sum())
            rec._bump(f"xfer_{r}_n", m.sum())
    src = np.asarray(c["src"], np.int64)
    dst = np.asarray(c["dst"], np.int64)
    if rec.gen_ids:
        gen = np.isin(src, np.fromiter(rec.gen_ids, np.int64))
        rec._bump("gen_read_bytes", nb[gen & (path == S.P_NVL_READ) & ok].sum())
    dur = np.maximum(t1 - t0, 0.0)
    qw = np.maximum(t0 - t, 0.0)
    rec._hist_many(S.H["transfer_ns"], dur * 1e9)
    rec._hist_many(S.H["transfer_queue_ns"], qw * 1e9)
    # per path (level 1 too): duration, queue wait, bytes -- the communication overhead without per-move rows
    for p in np.unique(path[ok]).tolist() if ok.any() else ():
        m = ok & (path == p)
        name = S.PATHS[p] if 0 <= p < len(S.PATHS) else f"p{p}"
        rec._hist_many(rec.hist_id(f"xfer_{name}_ns", "ns"), dur[m] * 1e9)
        rec._hist_many(rec.hist_id(f"xfer_{name}_queue_ns", "ns"), qw[m] * 1e9)
        rec._hist_many(rec.hist_id(f"xfer_{name}_bytes", "B"), nb[m])
    with np.errstate(divide="ignore", invalid="ignore"):
        mbps = np.where(dur > 0, nb / np.maximum(dur, 1e-12) / 1e6, np.nan)
    rec._hist_many(S.H["transfer_mbps"], mbps[np.isfinite(mbps)])
    return _links(rec, t0, t1, nb, path, ok, src, dst)


def _links(rec, t0, t1, nb, path, ok, sc, dc):
    """Per-second link rows: a transfer's bytes are spread over the seconds it occupies; out at src, in at dst."""
    sel = np.flatnonzero(ok)
    if not sel.size:
        return []
    a, b = t0[sel], np.maximum(t1[sel], t0[sel])
    k0 = np.floor(a)
    nbin = (np.floor(b) - k0).astype(np.int64) + 1
    rep = np.repeat(np.arange(sel.size), nbin)
    first = np.repeat(np.cumsum(nbin) - nbin, nbin)
    k = k0[rep] + (np.arange(rep.size) - first)
    lo, hi = np.maximum(a[rep], k), np.minimum(b[rep], k + 1)
    busy = np.maximum(hi - lo, 0.0)
    dur = (b - a)[rep]
    share = np.where(dur > 0, busy / np.where(dur > 0, dur, 1.0), 1.0)
    keep = (busy > 0) | (nbin[rep] == 1)
    rep, k, busy, share = rep[keep], k[keep], busy[keep], share[keep]
    byts = nb[sel][rep] * share
    pth = path[sel][rep]
    bins, devs, paths, dirs, bys, bus = [], [], [], [], [], []
    for code, d in ((sc[sel][rep], 0), (dc[sel][rep], 1)):
        m = code >= 0
        bins.append(k[m])
        devs.append(code[m])
        paths.append(pth[m])
        dirs.append(np.full(int(m.sum()), d, np.int64))
        bys.append(byts[m])
        bus.append(busy[m])
    bins, devs, paths, dirs = (np.concatenate(v) for v in (bins, devs, paths, dirs))
    bys, bus = np.concatenate(bys), np.concatenate(bus)
    if not bins.size:
        return []
    nd, npth = int(devs.max()) + 1, len(S.PATHS) + 1
    key = ((bins.astype(np.int64) * nd + devs) * npth + paths) * 2 + dirs
    uk, inv = np.unique(key, return_inverse=True)
    sb = np.bincount(inv, weights=bys)
    su = np.bincount(inv, weights=bus)
    sn = np.bincount(inv)
    d_ = uk % 2
    rest = uk // 2
    p_ = rest % npth
    rest //= npth
    dev_ = rest % nd
    bin_ = rest // nd
    cols_l = [bin_.astype(np.float64), dev_, p_, d_, sb, su, sn]
    return [codec.table_chunk("link", S.COLS["link"], S.TYPES["link"], cols_l, columnar=True,
                              compress=rec.compress)]


def _d_invariant(rec, cols, t_now):
    rec._bump("invariant_violations", len(cols[0]))
    return []


def _d_evict(rec, cols, t_now):
    c = dict(zip(S.COLS["evict"], cols))
    rule = np.asarray(c["rule"], np.int64)
    w = np.asarray(c.get("every", np.ones(len(rule))), np.float64)  # (rows sampled 1 in `every`: weighted back)
    nb = np.asarray(c["bytes"], np.float64) * w
    for i, r in enumerate(S.EVICT_RULES):
        m = rule == i
        if m.any():
            rec._bump(f"evict_{r}_n", int(round(w[m].sum())))
            rec._bump(f"evict_{r}_bytes", nb[m].sum())
    return []


def _d_regret(rec, cols, t_now):
    c = dict(zip(S.COLS["regret"], cols))
    rec._bump("regret_n", len(c["t"]))
    rec._bump("regret_blocks", sum(c["lost_blocks"]))
    rec._hist_many(S.H["regret_since_drop_ms"], np.asarray(c["since_drop_s"], np.float64) * 1e3)
    return []


def _d_step(rec, cols, t_now):
    c = dict(zip(S.COLS["step"], cols))
    role = np.asarray(c["role"], np.int64)
    dur = np.asarray(c["dur_s"], np.float64)
    CTX, GEN = S.ROLES.index("ctx"), S.ROLES.index("gen")
    for r, ri in (("ctx", CTX), ("gen", GEN)):
        m = role == ri
        if m.any():
            rec._hist_many(S.H[f"{r}_step_ns"], dur[m] * 1e9)
    with np.errstate(divide="ignore", invalid="ignore"):
        tb = np.asarray(c["tok_max"], np.float64) / np.asarray(c["tok_mean"], np.float64)
        bb = np.asarray(c["batch_max"], np.float64) / np.asarray(c["batch_mean"], np.float64)
        kb = np.asarray(c["kv_max"], np.float64) / np.asarray(c["kv_mean"], np.float64)
    m = (role == CTX) & np.isfinite(tb)
    rec._hist_many(S.H["ctx_dep_tok_balance_milli"], tb[m] * 1e3)
    m = (role == GEN) & np.isfinite(bb)
    rec._hist_many(S.H["gen_dep_batch_balance_milli"], bb[m] * 1e3)
    m = (role == GEN) & np.isfinite(kb)
    rec._hist_many(S.H["gen_dep_kv_balance_milli"], kb[m] * 1e3)
    return []


def _d_forecast(rec, cols, t_now):
    c = dict(zip(S.COLS["forecast"], cols))
    k = np.asarray(c["fkind"], np.int64)
    err = np.abs(np.asarray(c["err_s"], np.float64)) * 1e3
    rec._hist_many(S.H["forecast_decode_err_ms"], err[(k == S.FC_DECODE_END) & np.isfinite(err)])
    rec._hist_many(S.H["forecast_arrival_err_ms"], err[(k == S.FC_NEXT_ARRIVAL) & np.isfinite(err)])
    return []


_DERIVE = {"invariant": _d_invariant, "request": _d_request, "stage": _d_stage, "transfer": _d_transfer,
           "evict": _d_evict, "regret": _d_regret, "step": _d_step, "forecast": _d_forecast}
