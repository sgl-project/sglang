# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checksum mode of a decode rank's landings (``ATRIUM_SGL_CHECKSUM_D`` = 1, with ``ATRIUM_SGL_CHECKSUM`` = N > 0):
are the bytes a landing read the bytes a prefill stage computed for those blocks?

A decode rank never computes a prompt's blocks, and the digests a prefill stage records stay in its own process
(``readcheck.py``). So the rank logs, and the readout compares offline. Once a landing's reads ended and its words held
(``genland.py``, before LANDED hands the pages to SGLang), every N-th landed page is digested on the rank's GPU with
the prefill stages' digest: per prefill stage, its own buffers in its own order (each member's export, asked for at
READY), so that a page's digest for stage s is the one stage s records for the same bytes. The check thread logs one
line per landing: the checked positions, their block keys (under the request's ``cache_salt``, as the stage's) and
each stage's digests. With the same switch each prefill stage logs every digest it records by key (``checksum
written``). A landed page is good when its digest is one of those its key was recorded with, at the same stage.

``ATRIUM_SGL_CHECKSUM_D_CORRUPT`` = n (a positive control, tests only): the n-th landing this rank checks has one word
of its first checked page flipped, in place, before the digest (the line says ``corrupt=<position>``)."""

import collections
import logging
import queue
import time
from typing import Optional

import numpy as np

from atrium.service import protocol as P

from .arenamem import device_thread
from .rankstate import reuse_salt
from .readcheck import mix

log = logging.getLogger("atrium.sglang.d")

#: the counters a checking decode rank's stats line always carries
STAT_KEYS = ("checksum_d_landings", "checksum_d_pages", "checksum_d_errors")


class LandCheck:
    """One decode rank's landing digests. ``digests``: a ``readcheck.TorchDigests`` over the rank's buffers (or a
    stand-in with its ``launch_pages``); ``tpb``: tokens per page."""

    def __init__(self, tpb: int, every: int, digests, corrupt: int = 0, start_thread: bool = True,
                 device: Optional[int] = None):
        self.tpb, self.every, self.digests, self.corrupt = int(tpb), int(every), digests, int(corrupt)
        self.members = ()  # a prefill server's members, in stage order (READY): the stages' layouts
        self.layout = None  # each stage's buffers, as indices into the rank's buffers in that stage's order
        self.nland = 0
        self.stats = collections.Counter(dict.fromkeys(STAT_KEYS, 0))  # (the check thread's)
        self.rstats = collections.Counter(checksum_d_no_layout=0)  # (the pool thread's)
        self.q: "queue.Queue" = queue.Queue()
        self.thread = None
        if start_thread:
            self.thread = device_thread(self._run, device, "atrium-d-check")
            self.thread.start()

    @classmethod
    def build(cls, mover, tpb: int, every: int, corrupt: int) -> "LandCheck":
        from .readcheck import TorchDigests

        digests = TorchDigests.own_stream(mover, None, tpb)
        return cls(tpb, every, digests, corrupt, device=mover.device)

    # ---- scheduler thread ----
    def begun(self, req, k: int) -> list:
        """A landing of [0, k) of ``req`` starts: what its check needs later (tokens, salt, room, its sources)."""
        return [np.asarray(req.origin_input_ids[: k * self.tpb], np.int64), getattr(req, "cache_salt", None),
                getattr(req, "bootstrap_room", None), []]

    # ---- pool thread ----
    def stages(self, mover) -> Optional[list]:
        """Each prefill stage's buffers as the rank's buffer indices, in that stage's order (its export's); None
        until every member's export is known, or when a stage has a buffer this rank does not."""
        if self.layout is None and self.members:
            at = {b.key: i for i, b in enumerate(mover.bufs)}
            hbm = [(mover.peers.get(n) or {}).get("hbm") for n in self.members]
            if all(hbm) and all(k in at for h in hbm for k in h):
                self.layout = [[at[k] for k in h] for h in hbm]
        return self.layout

    def landed(self, rec, mover) -> None:
        """Landing ``rec``'s reads ended and held: queue the digest of every N-th of its pages."""
        layout = self.stages(mover)
        if layout is None:
            self.rstats["checksum_d_no_layout"] += 1
            return
        pos = np.arange(0, rec.k, self.every)
        self.nland += 1
        flip = None
        if self.corrupt and self.nland == self.corrupt and pos.size:
            flip = (layout[0][0], int(rec.pages[pos[0]]))
            log.warning("ATRIUM_SGL D checksum: CHECKSUM_D_CORRUPT (test) flipped one word of page %d, position %d "
                        "of %s, before its digest", flip[1], int(pos[0]), rec.rid)
        try:
            host, _, ev = self.digests.launch_pages(rec.pages[pos], flip)
        except Exception:  # noqa: BLE001 - a diagnosis: counted, the landing ends as without it
            self.rstats["checksum_d_launch_errors"] += 1
            log.exception("ATRIUM_SGL D checksum: digest of %s failed", rec.rid)
            return
        self.q.put((rec.rid, rec.k, pos, layout, rec.check, host, ev, None if flip is None else int(pos[0])))

    def counters(self) -> dict:
        return {**self.stats, **self.rstats, "checksum_d_pending": self.q.qsize()}

    def void(self, rid: str, why: str) -> None:
        """(scheduler thread, ATRIUM_D_LAND_ADOPT) A digested landing failed at its take-over: its pages may have been
        reused before the digest read them, so its line names nothing."""
        log.info("ATRIUM_SGL D checksum void rid=%s why=%s", rid, why)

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
        """One queued landing, once its digest is done: its line."""
        rid, k, pos, layout, (tokens, salt, room, srcs), host, ev, flip = item
        while not ev.query():
            time.sleep(5e-4)
        try:
            sums = np.asarray(host)
            keys = P.chain_keys(tokens, self.tpb, k, reuse_salt(salt))
            kb = len(keys) // k
            digests = [mix(sums[idx]) for idx in layout]
            self.stats["checksum_d_landings"] += 1
            self.stats["checksum_d_pages"] += int(pos.size)
            log.info("ATRIUM_SGL D checksum rid=%s room=%s k=%d pos=%s keys=%s %s srcs=%s corrupt=%s", rid, room, k,
                     ",".join(map(str, pos.tolist())), ",".join(keys[i * kb:(i + 1) * kb].hex() for i in pos.tolist()),
                     " ".join(f"stage{s}=" + ",".join(f"{int(v):x}" for v in d) for s, d in enumerate(digests)),
                     ",".join(f"{lid}:{a}-{b}" for lid, a, b in srcs) or "-", "-" if flip is None else flip)
        except Exception:  # noqa: BLE001 - a diagnosis: counted, the next landing is checked
            self.stats["checksum_d_errors"] += 1
            log.exception("ATRIUM_SGL D checksum: check of %s failed", rid)
