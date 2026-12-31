# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage 0's prefill decisions, carried to stages 1..n-1 on the request stream.

Every pipeline stage runs the same admission loop on the same requests, one stage after the other within a scheduler
iteration: stage k ingests at the start of iteration i exactly what stage k-1 sent at the end of its iteration i
(``_pp_send_reqs_to_next_stage``). Stage 0 appends one ``Verdicts`` object holding the gate and lookup verdicts it
took in iteration i; stage k removes it before dispatch (``process_input_requests``) and replays the verdicts for its
own checks of the same requests, in order per request; the received list (verdicts included) goes on to stage k+1
unchanged. No socket, no wait: the verdicts of iteration i are always there before stage k's iteration i decides.

Checked against SGLang's PP prefill loop: the received list is dispatched as a copy and sent on, pickled, at the end
of the iteration, after the batch was built; objects of unknown types pass through."""

import collections
from typing import List, NamedTuple, Tuple

from .schedpost import DeferredLogger
from .settings import PrefillSettings

log = DeferredLogger("atrium.sglang.p")


class AtPick(NamedTuple):
    """A lookup verdict's plan for a request admitted at its pick (ATRIUM_SGL_P_GRANT_AT_PICK): no plan is held yet;
    each stage reads what its own PLAN grants once stage 0's load sent the request's ADMIT. ``ref``: its id at the
    service."""

    ref: str


AtPick.key = AtPick.ref  # the pick tables' key: ``ref`` itself (``chainadopt.Pick`` adds its attempt)


class Verdicts:
    """Rides the pipeline's request list: [(rid, kind, value)] in stage 0's order ("g": admit, "l": (n, dev, plan), "t":
    the plan as stage 0 took it at its load (None: the one of the lookup; False: voided, nobody reads); "L": the tier
    rows its lead claim took, leadclaim.py). A plan may be an ``AtPick``: no "t" follows for it."""

    __slots__ = ("items",)

    def __init__(self, items):
        self.items = items

    def __reduce__(self):
        return Verdicts, (self.items,)


def without_verdicts(recv_reqs: list) -> list:
    """``recv_reqs`` without the verdicts (itself when it holds none): SGLang's dispatcher rejects unknown types."""
    if not any(isinstance(x, Verdicts) for x in recv_reqs):
        return recv_reqs
    return [x for x in recv_reqs if not isinstance(x, Verdicts)]


class PPRelay:
    executor = None  # installed only on the opt-in executor replay

    def __init__(self, stage: int, nstages: int):
        self.stage, self.nstages = stage, nstages
        self.out: List[tuple] = []
        self.inq = collections.defaultdict(collections.deque)  # (rid, kind) -> values in stage 0's order
        self.sent = 0
        self.received = 0

    def put(self, rid: str, kind: str, value) -> None:
        if self.nstages > 1 and self.stage == 0:
            if self.executor is not None and self.executor.put(rid, kind, value):
                return
            self.out.append((rid, kind, value))

    def take(self, rid: str, kind: str) -> Tuple[bool, object]:
        if self.executor is not None and (kind in ("g", "t", "L") or self.executor.scheduling):
            return self.executor.take(rid, kind)
        dq = self.inq.get((rid, kind))
        if not dq:
            return False, None
        v = dq.popleft()
        if not dq:
            del self.inq[(rid, kind)]
        return True, v

    def outgoing(self, recv_reqs: list) -> list:
        """Stage 0: the list to send on, with this iteration's verdicts appended (none: the list itself)."""
        if not self.out:
            return recv_reqs
        items, self.out = self.out, []
        self.sent += len(items)
        return [*recv_reqs, Verdicts(items)]

    def incoming(self, recv_reqs: list) -> list:
        """Stages 1..n-1: take the verdicts out of the list to dispatch (the caller's list, which is forwarded,
        keeps them). Returns ``recv_reqs`` itself when it holds none."""
        kept = without_verdicts(recv_reqs)
        if kept is not recv_reqs:
            for x in recv_reqs:
                if isinstance(x, Verdicts):
                    for rid, kind, value in x.items:
                        self.inq[(rid, kind)].append(value)
                    self.received += len(x.items)
        return kept

    def forget(self, rid: str) -> None:
        if self.executor is not None:
            self.executor.forget(rid)
        self.inq.pop((rid, "g"), None)
        self.inq.pop((rid, "l"), None)
        self.inq.pop((rid, "t"), None)
        self.inq.pop((rid, "L"), None)


def read_ahead(sched, stage: int, nstages: int, poster) -> bool:
    """ATRIUM_SGL_P_READ_AHEAD: every stage picks its next batch at the launch of the current one (SGLang's
    ``pp_pick_ahead``, from the setting and the engine alone, so all stages pick the same batches), and each stage's
    native poster reads it without waiting for the forwards already launched (``nativepost.fence_word``)."""
    if not PrefillSettings.read("read_ahead"):
        return False
    no = ("no pipeline stages" if nstages < 2
          else None if hasattr(type(sched), "pp_pick_ahead") else "this SGLang picks only at its launch")
    if no:
        log.error("ATRIUM_SGL_P_READ_AHEAD=1 refused (%s): each batch is picked and read as before", no)
        return False
    sched.pp_pick_ahead = True
    if poster is not None:
        poster.read_ahead = True
    log.info("ATRIUM_SGL P stage %d/%d: read_ahead=1 (pick at the previous launch; fence %s)", stage, nstages,
             "for the grant deadline only" if poster is not None else "kept as a readiness word")
    return True
