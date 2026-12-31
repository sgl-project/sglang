# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clash trace (``ATRIUM_CLASH_TRACE``, off by default): a decode rank's page events in a ring, said to the rank log
when a page turns out to be in two places at once.

A hold clash (the keeper's ``hold_clash_pages``) means the allocator handed out a page a hold still held: some path
freed it while the owner map still named a hold, or freed it twice. The counter says that it happened, not which path
did it. With the switch on, each decode rank keeps the last ``SIZE`` page events of its keeper, local room and
demotions (scheduler and pool thread): holds, shrinks, forgets, drops, drop_rid, release_all, local-room offers,
takes and tombstones, landings and adopts (the pages SGLang allocated to a request, as the keeper first sees them),
demotion starts and ends, the pages a demotion's read keeps out of a free, and every free the keeper makes. Each entry:
sequence, monotonic ns, thread, event, pages, hold id(s), rid, unit id (a local-room unit, a demotion's token, a
landing's row), generation (a hold's slot), count, and a short note (a free's path).

A clash is noted where it is seen: a hold whose pages are held (``hold``), and a landing whose pages are held
(``land``: the allocator gave a request a held page; its hold clash comes when the request ends). The first ``DUMPS``
clashes of each kind each say, one compact JSON line per entry after the prefix ``CLASH_TRACE``: a header naming the
clashing pages and their two owners, then, in order, every entry still in the ring that touched a clashing page and
the ``BEFORE`` entries before the clash. At most ``CAP`` bytes per rank are said. Off, each hook costs one attribute
check; the ring writes need no lock (one ``next`` and one list store each)."""
import itertools
import json
import threading
import time

import numpy as np

__all__ = ["ClashTrace"]


def _runs(p: np.ndarray, cap: int) -> list:
    """``p`` as [first, count] runs of consecutive ids, at most ``cap`` of them."""
    if not len(p):
        return []
    cut = np.flatnonzero(np.diff(p) != 1) + 1
    lo, hi = np.r_[0, cut][:cap], np.r_[cut, len(p)][:cap]
    return [[int(p[a]), int(b - a)] for a, b in zip(lo, hi)]


def _ints(x):
    return x if x is None or isinstance(x, (int, str)) else [int(v) for v in np.asarray(x).ravel()]


class ClashTrace:
    SIZE = 1 << 16
    BEFORE = 200
    DUMPS = 4
    CAP = 5 << 20
    RUNS = 32  # (a line's page runs; its pages that clash are listed whole)

    def __init__(self, num_pages: int, say):
        self.say = say
        self.ring = [None] * self.SIZE
        self.seq = itertools.count()
        self.num_pages = num_pages
        self.dumps = {"hold": 0, "land": 0}
        self.said = 0  # bytes said
        self.moving = {}  # (pool thread) a demotion's token -> its source pages, until it reports

    def note(self, ev: str, pages=None, hid=-1, rid=None, uid=-1, gen=None, k=-1, x=None) -> int:
        i = next(self.seq)
        pg = None if pages is None else np.array(pages, np.int32).ravel()  # (4 bytes a page: a copy per event)
        own = np.array(hid, np.int32).ravel() if isinstance(hid, np.ndarray) else hid
        self.ring[i & (self.SIZE - 1)] = (i, time.monotonic_ns(), threading.get_ident(), ev, pg, own, rid, uid,
                                          gen, k, x)
        return i

    def demote(self, tok, src, mid) -> None:
        self.moving[tok] = src = np.array(src, np.int32)
        self.note("demote", src, uid=tok, k=mid)

    def demote_end(self, tok, ok, void: bool) -> None:
        self.note("demote_end", self.moving.pop(tok, None), uid=tok, x=f"{ok}{'/void' if void else ''}")

    def clash(self, kind: str, pages, owners, holds, hid=-1, rid=None, uid=-1, gen=None) -> None:
        """``pages`` (held by ``owners``, hold ids of ``holds``) met again: by the new hold ``hid`` of ``rid``, or by
        a landing of ``rid`` on row ``uid``."""
        pages, owners = np.asarray(pages, np.int64), np.asarray(owners, np.int64)
        at = self.note("clash_" + kind, pages, owners, rid, uid, gen, len(pages))
        if self.dumps[kind] >= self.DUMPS or self.said >= self.CAP:
            return
        self.dumps[kind] += 1
        old = [{"hid": int(h), "rid": holds[int(h)].rid if int(h) in holds else None,
                "gen": _ints(holds[int(h)].slot) if int(h) in holds else None,
                "pages": [int(p) for p in pages[owners == h]]} for h in np.unique(owners)]
        names = {t.ident: t.name for t in threading.enumerate()}
        head = {"ev": "clash", "kind": kind, "n": self.dumps[kind], "pages": [int(p) for p in pages], "old": old,
                "new": {"hid": int(hid), "rid": rid, "row": _ints(uid), "gen": _ints(gen)}, "threads": names}
        if not self._line(head):
            return
        mark = np.zeros(self.num_pages, bool)
        mark[pages] = True
        ents = sorted((e for e in list(self.ring) if e is not None and e[0] <= at), key=lambda e: e[0])
        lens = [0 if e[4] is None else len(e[4]) for e in ents]
        hit = np.zeros(len(ents), bool)
        if sum(lens):
            cat = np.concatenate([e[4] for e in ents if e[4] is not None])
            hit[np.repeat(np.arange(len(ents)), lens)[mark[cat]]] = True
        shown = 0
        for e, h in zip(ents, hit):
            if not h and e[0] < at - self.BEFORE:
                continue
            pg = e[4]
            line = {"s": e[0], "t": e[1], "th": e[2], "ev": e[3], "hid": _ints(e[5]), "rid": e[6], "uid": _ints(e[7]),
                    "gen": _ints(e[8]), "k": _ints(e[9]), "x": e[10], "n": 0 if pg is None else len(pg)}
            if pg is not None:
                line["pg"] = _runs(pg, self.RUNS)
                if h:
                    line["hit"] = [int(p) for p in pg[mark[pg]]]
            if not self._line(line):
                break
            shown += 1
        self._line({"ev": "clash_end", "kind": kind, "n": self.dumps[kind], "lines": shown, "said": self.said},
                   force=True)

    def _line(self, d: dict, force: bool = False) -> bool:
        text = "CLASH_TRACE " + json.dumps(d, separators=(",", ":"))
        if not force and self.said + len(text) > self.CAP - 256:  # (room for the closing line)
            return False
        self.said += len(text) + 1
        self.say(text)
        return True
