from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Dict, Optional

from sglang.srt.managers.scheduler_components.request_list import ListKind

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

# The map is swept no sooner than at this size.
MIN_SWEEP_SIZE = 1024

# Lists that hold a request after its final output has already gone out (and the
# tokenizer has dropped its rid). Excluding them keeps immediate retries/reuses
# accepted and preserves TP parity (DEFERRED is held only on the output rank).
_POST_OUTPUT_LIST_KINDS = frozenset(
    {
        ListKind.DEFERRED,
        ListKind.PD_RELEASING,
        ListKind.PD_OFFLOADING,
    }
)


class LiveRids:
    """The live request each queued rid belongs to, for refusing a second live
    request with the same rid on this scheduler rank.

    A tokenizer worker checks a rid only against its own requests, so with
    several workers two clients can both send one caller-supplied rid (#49903).
    The scheduler refuses a second live request with the same rid at intake.

    A request is live while it is in one of the scheduler's request lists
    (``Req.owner_list``), except post-output lists (``DEFERRED``,
    ``PD_RELEASING``, ``PD_OFFLOADING``): those hold requests whose final
    response has already gone out and whose rid the tokenizer has already
    dropped (and ``DEFERRED`` is held only on the output rank, while every TP
    rank must refuse the same requests). Requests leave the lists through many
    paths, so an entry is checked when it is read instead of removed when its
    request ends: a stale entry is simply ignored. Entries hold weak references,
    so a stale one keeps no request alive, and they are swept whenever the map
    doubles, keeping it within twice the live requests at O(1) amortized per
    request.
    """

    def __init__(self) -> None:
        self._reqs: Dict[str, weakref.ref[Req]] = {}
        self._sweep_size = MIN_SWEEP_SIZE

    def get(self, rid: Optional[str]) -> Optional[Req]:
        """The live request holding `rid`, or None."""
        ref = self._reqs.get(rid) if rid is not None else None
        if ref is None:
            return None
        req = ref()
        return req if _is_live(req) else None

    def add(self, req: Req) -> None:
        """Record a request the scheduler is about to queue; it counts while it
        is in a list."""
        if req.rid is None:
            return
        # Swept before the request is recorded: it is in no list yet.
        if len(self._reqs) >= self._sweep_size:
            self._reqs = {
                rid: ref for rid, ref in self._reqs.items() if _is_live(ref())
            }
            self._sweep_size = max(MIN_SWEEP_SIZE, 2 * len(self._reqs))
        self._reqs[req.rid] = weakref.ref(req)

    def __len__(self) -> int:
        return len(self._reqs)


def _is_live(req: Optional[Req]) -> bool:
    return (
        req is not None
        and req.owner_list is not None
        and req.owner_list.kind not in _POST_OUTPUT_LIST_KINDS
    )
