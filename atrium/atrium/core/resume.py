"""Resume points: where on the directory's chains a request can resume, and which window snapshot serves it.

A resume point at block q needs FA blocks [0, q) resident and, with window lifecycles, a window snapshot that serves q:
one at q, or one beyond q on a continuation of the chain whose rewind tail reaches back to q. Without window
lifecycles every resident block is a resume point (`Directory.block_resume`) and none of this is consulted.
"""
import bisect

from .config import CTX, GPU


def cont_snap(r0, m, lim, exclude=None):
    """A snapshot at q in (m, lim] on a continuation of position m of r0 (not through child `exclude`) whose
    rewind tail reaches back to m: it serves a resume at m."""
    stack = [(r0, m)]
    while stack:
        r, frm = stack.pop()
        qs = r.snap_q
        if qs:
            i = bisect.bisect_right(qs, frm)
            while i < len(qs) and qs[i] <= lim:
                s = r.snaps[qs[i]]
                if qs[i] - m <= s.rb:
                    return s
                i += 1
        for c in r.children:
            if c is not exclude and frm <= c.pos0 <= lim:
                stack.append((c, c.pos0))
    return None


def run_may_be_in(run, relevant):
    """Necessary for any unit of run (its tail with the snapshots on it) to hold bytes in `relevant`."""
    for c in run.ext:
        if c.loc in relevant and not c.secondary:
            return True
    for s in run.snaps.values():
        if s.loc in relevant:
            return True
    return False


def snap_may_be_in(sn, relevant):
    """Necessary for a snapshot's unit (itself, or its run's tail) to hold bytes in `relevant`."""
    return sn.loc in relevant or run_may_be_in(sn.run, relevant)


def first_in(run, cut, relevant):
    """Where a tail of `run` dropped for room in the locations `relevant` starts, at or after `cut`: its first block
    held there, so that blocks held elsewhere only stay; run.end if none (a snapshot there goes on its own)."""
    lo = run.end
    for c in run.ext:
        if c.b > cut and not c.secondary and c.loc in relevant and c.a < lo:
            lo = c.a
    return max(cut, lo)


def best_snap(segs, rb):
    """Largest resume point on the path `segs` (deepest first) that a snapshot serves: a snapshot on the path,
    or (rewind tail) a snapshot at most rb blocks beyond a point where some branch leaves the path."""
    below = None  # the path's run below the current one
    for r, _, hi in segs:
        bq, bs = 0, None
        if rb:
            s = cont_snap(r, hi, hi + rb, exclude=below)
            if s is not None:
                return hi, s
        if r.snap_q:
            i = bisect.bisect_right(r.snap_q, hi) - 1
            if i >= 0:
                bq = r.snap_q[i]
                bs = r.snaps[bq]
        if rb:
            for ch in r.children:
                c = ch.pos0
                if ch is not below and bq < c < hi:
                    s = cont_snap(ch, c, c + rb)
                    if s is not None:
                        bq, bs = c, s
        if bs is not None:
            return bq, bs
        below = r
    return 0, None


def pred_snap(run, q):
    """Nearest non-secondary snapshot before q on the chain through run."""
    i = bisect.bisect_left(run.snap_q, q) - 1
    while i >= 0:
        s = run.snaps[run.snap_q[i]]
        if not s.secondary:
            return s
        i -= 1
    r, hi = run.parent, run.pos0
    while r is not None:
        i = bisect.bisect_right(r.snap_q, hi) - 1
        while i >= 0:
            s = r.snaps[r.snap_q[i]]
            if not s.secondary:
                return s
            i -= 1
        hi, r = r.pos0, r.parent
    return None


def below(t, run, q):
    """Is snapshot t on a continuation of position q of `run` (beyond q)?"""
    r, pos = t.run, t.q
    if r is run:
        return pos > q
    while r is not None:
        pos, r = r.pos0, r.parent
        if r is run:
            return q <= pos
    return False


def rest_mains(r, lo, hi, st):
    """Spans of [lo, hi) of run r whose main copy rests off st where readers read it (no request's pages, not moving
    or offered, readable, no ctx GPU): a hand-off leaves them (D1, D2, I2; the gen takes the rest, D3)."""
    return [(max(c.a, lo), min(c.b, hi)) for c in r.ext
            if c.main and c.loc is not st and c.a < hi and c.b > lo and not (c.pins or c.moving or c.offered)
            and c.loc.loc.readable and not (c.loc.loc.kind == GPU and c.loc.loc.role == CTX)]
