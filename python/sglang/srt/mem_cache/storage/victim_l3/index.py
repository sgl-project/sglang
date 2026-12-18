"""Bookkeeping of the victim L3 tier: write pacing,
the remote block arena and the index of stored objects. Nothing here moves bytes."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

BLOCK_BYTES = 2 << 20


class Pacer:
    """Bytes-per-second pacing that delays and never refuses;
    up to burst_s worth of rate goes out at once."""

    def __init__(self, rate_bps: float, burst_s: float = 0.25):
        self.rate = float(rate_bps)
        self.burst = float(burst_s)
        self.t = 0.0

    def delay(self, nbytes: int, now: Optional[float] = None) -> float:
        if self.rate <= 0:
            return 0.0
        now = time.monotonic() if now is None else now
        self.t = max(self.t, now - self.burst) + nbytes / self.rate
        return max(0.0, self.t - now)


class Segment:
    """This rank's slice of one lender's memory."""

    __slots__ = (
        "idx",
        "lender",
        "session",
        "base",
        "length",
        "token_addr",
        "token",
        "healthy",
        "errors",
        "down_t",
    )

    def __init__(self, idx, lender, session, base, length, token_addr, token):
        self.idx, self.lender, self.session = idx, lender, session
        self.base, self.length = base, length
        self.token_addr, self.token = token_addr, token
        self.healthy, self.errors, self.down_t = True, 0, 0.0


class BlockArena:
    """Fixed-size blocks over this rank's segments. The free stack interleaves segments,
    so an op's blocks spread round-robin over the lenders' NICs.
    Blocks of a segment that is down are parked until it is back.
    Callers hold the index lock."""

    def __init__(self, segments: list[Segment], block: int = BLOCK_BYTES):
        self.block = block
        per = np.array([s.length // block for s in segments], dtype=np.int64)
        seg_of = np.repeat(np.array([s.idx for s in segments], dtype=np.int64), per)
        if len(per):
            k = np.concatenate([np.arange(p, dtype=np.int64) for p in per])
        else:
            k = np.zeros(0, np.int64)
        order = np.lexsort((seg_of, k))  # stride-major, segment-minor
        bases = np.zeros(max([s.idx for s in segments], default=-1) + 1, np.int64)
        for s in segments:
            bases[s.idx] = s.base
        self.seg = seg_of[order].astype(np.int32)
        self.addr = bases[self.seg] + k[order] * block
        self.n = int(self.seg.size)
        self.stack = np.arange(self.n - 1, -1, -1, dtype=np.int32)  # pops block 0 first
        self.top = self.n
        self.parked: dict[int, list[int]] = {}

    def alloc(self, count: int, seg_ok: np.ndarray) -> Optional[np.ndarray]:
        got: list = []
        have = 0
        while have < count and self.top > 0:
            take = min(count - have, self.top)
            cand = self.stack[self.top - take : self.top].copy()
            self.top -= take
            ok = seg_ok[self.seg[cand]]
            if not ok.all():
                for b in cand[~ok].tolist():
                    self.parked.setdefault(int(self.seg[b]), []).append(b)
                cand = cand[ok]
            got.append(cand)
            have += int(cand.size)
        blocks = np.concatenate(got) if got else np.zeros(0, np.int32)
        if have < count:
            self.release(blocks)
            return None
        return blocks[::-1].copy()  # ascending stack order: interleaved segments

    def release(self, blocks: np.ndarray) -> None:
        n = int(blocks.size)
        if n:
            self.stack[self.top : self.top + n] = blocks[::-1]
            self.top += n

    def unpark(self, seg: int) -> int:
        blocks = self.parked.pop(seg, [])
        self.release(np.array(blocks, dtype=np.int32))
        return len(blocks)

    def extents(self, blocks: np.ndarray, off: int, n: int) -> list:
        """(segment, remote address, bytes) covering op-stream bytes [off, off + n)."""
        out = []
        b = self.block
        while n > 0:
            i, o = divmod(off, b)
            take = min(n, b - o)
            blk = int(blocks[i])
            out.append((int(self.seg[blk]), int(self.addr[blk]) + o, take))
            off += take
            n -= take
        return out


class _Rows:
    """Preallocated object records with a free stack; grows by doubling."""

    def __init__(self, cap: int):
        cap = max(16, int(cap))
        self.op = np.zeros(cap, np.int32)
        self.off = np.zeros(cap, np.int64)
        self.fp = np.zeros(cap, np.uint32)
        self.stack = np.arange(cap - 1, -1, -1, dtype=np.int64)
        self.top = cap

    def _grow(self) -> None:
        cap = self.op.size
        self.op = np.concatenate((self.op, np.zeros(cap, np.int32)))
        self.off = np.concatenate((self.off, np.zeros(cap, np.int64)))
        self.fp = np.concatenate((self.fp, np.zeros(cap, np.uint32)))
        stack = np.empty(2 * cap, np.int64)
        stack[: self.top] = self.stack[: self.top]
        stack[self.top : self.top + cap] = np.arange(2 * cap - 1, cap - 1, -1)
        self.stack, self.top = stack, self.top + cap

    def take_many(self, n: int) -> np.ndarray:
        while self.top < n:
            self._grow()
        self.top -= n
        return self.stack[self.top : self.top + n][::-1].copy()

    def give_many(self, rows: np.ndarray) -> None:
        n = int(rows.size)
        self.stack[self.top : self.top + n] = rows
        self.top += n


class OpIndex:
    """What L3 holds, kept off the cyclic GC: object key -> row over numpy records,
    per-op arrays, and an op-granular LRU (doubly linked, coldest first).
    An object key is (pool name, page key);
    an op is the objects one write stored together.
    Callers hold the backend's index lock."""

    def __init__(self, max_ops: int, obj_cap: int = 1 << 16):
        self.max_ops = m = max(1, int(max_ops))
        self.H = m  # LRU sentinel
        self.prev = np.full(m + 1, m, np.int32)
        self.next = np.full(m + 1, m, np.int32)
        self.live = np.zeros(m, np.uint8)
        self.bad = np.zeros(m, np.uint8)
        self.reads = np.zeros(m, np.int32)
        self.pins = np.zeros(m, np.int32)
        self.keep_until = np.zeros(m, np.float64)
        self.blocks: list = [None] * m
        self.keys: list = [None] * m
        self.free_ops = np.arange(m - 1, -1, -1, dtype=np.int32)
        self.free_top = m
        self.obj: dict = {}
        self.rows = _Rows(obj_cap)
        self.n_live = 0
        self.used_blocks = 0

    # LRU

    def _unlink(self, o: int) -> None:
        p, n = int(self.prev[o]), int(self.next[o])
        self.next[p] = n
        self.prev[n] = p

    def _push_hot(self, o: int) -> None:
        last = int(self.prev[self.H])
        self.next[last] = o
        self.prev[o] = last
        self.next[o] = self.H
        self.prev[self.H] = o

    def _push_cold(self, o: int) -> None:
        first = int(self.next[self.H])
        self.prev[first] = o
        self.next[o] = first
        self.prev[o] = self.H
        self.next[self.H] = o

    def touch_hot(self, o: int) -> None:
        self._unlink(o)
        self._push_hot(o)

    def demote(self, o: int, keep_until: float) -> None:
        """Move o to the cold end; it is evicted after its keep window, others first."""
        self._unlink(o)
        self._push_cold(o)
        self.keep_until[o] = keep_until

    def lru_order(self) -> list:
        out, o = [], int(self.next[self.H])
        while o != self.H:
            out.append(o)
            o = int(self.next[o])
        return out

    # Lookups

    def find(self, key) -> int:
        """The usable op holding key, or -1."""
        r = self.obj.get(key)
        if r is None:
            return -1
        o = int(self.rows.op[r])
        return o if self.live[o] and not self.bad[o] else -1

    # Commit and evict

    def commit(self, *, blocks: np.ndarray, keys: tuple, offs, fps) -> int:
        """Make an op visible whole; returns its id.
        Every resource is taken before any key is published,
        so a raise leaves the index unchanged."""
        if self.free_top <= 0:
            raise RuntimeError("no free op slot")
        rows = self.rows.take_many(len(keys))
        self.free_top -= 1
        o = int(self.free_ops[self.free_top])
        self.live[o], self.bad[o], self.reads[o] = 1, 0, 0
        self.pins[o], self.keep_until[o] = 0, 0.0
        self.blocks[o], self.keys[o] = blocks, keys
        self.rows.op[rows], self.rows.off[rows], self.rows.fp[rows] = o, offs, fps
        self.obj.update(zip(keys, rows.tolist()))
        self._push_hot(o)
        self.n_live += 1
        self.used_blocks += int(blocks.size)
        return o

    def evict(self, o: int) -> np.ndarray:
        """Remove an op whole; returns its blocks for the arena."""
        keys = self.keys[o]
        rows = np.fromiter((self.obj.get(k, -1) for k in keys), np.int64, len(keys))
        mine = rows >= 0
        mine[mine] = self.rows.op[rows[mine]] == o
        for i in np.flatnonzero(mine).tolist():
            del self.obj[keys[i]]
        self.rows.give_many(rows[mine])
        self._unlink(o)
        blocks = self.blocks[o]
        self.live[o], self.pins[o] = 0, 0
        self.blocks[o] = self.keys[o] = None
        self.free_ops[self.free_top] = o
        self.free_top += 1
        self.n_live -= 1
        self.used_blocks -= int(blocks.size)
        return blocks

    def pick_victim(self, now: float, scan: int) -> tuple[int, Optional[str]]:
        """(op, why): among the `scan` coldest unpinned ops a broken one,
        else the coldest past its keep window, else the coldest still in it;
        past the scan window any unpinned op. (-1, None) when every op is pinned."""
        o, n, first, first_kept = int(self.next[self.H]), 0, -1, -1
        while o != self.H and n < scan:
            if self.pins[o] == 0:
                if self.bad[o]:
                    return o, "bad"
                if self.keep_until[o] <= now:
                    if first < 0:
                        first = o
                elif first_kept < 0:
                    first_kept = o
            o, n = int(self.next[o]), n + 1
        if first >= 0:
            return first, "live"
        if first_kept >= 0:
            return first_kept, "kept"
        while o != self.H:
            if self.pins[o] == 0:
                return o, "live"
            o = int(self.next[o])
        return -1, None
