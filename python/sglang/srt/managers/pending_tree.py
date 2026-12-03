"""A radix tree over the requests waiting to be scheduled.

``--schedule-policy peek-lpm`` keeps one radix tree whose leaves are the
requests in the waiting queue, maintained incrementally (a request is inserted
when it joins the queue and removed when it leaves) instead of rebuilt per
scheduling pass. Requests that share a prefix share the tree's path for it, so
per-prefix questions about the queue (how many waiting requests will read this
prefix, how far does each waiting request match the KV cache) are answered once
per shared prefix rather than once per request.

The tree lives in the optional ``peek`` package (Rust core); install it with
``pip install "sglang[peek]"``.

Reference: PEEK (Xie et al., 2026), https://github.com/xiexbing/peek
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Dict, Iterable, Set

try:
    from peek._core import PendingTree as _PendingTree
except ImportError:  # pragma: no cover - peek is an optional extra
    _PendingTree = None

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


def peek_available() -> bool:
    return _PendingTree is not None


def _require_peek(what: str) -> None:
    if _PendingTree is None:
        raise ImportError(
            f"{what} requires the 'peek' package; install it with "
            '`pip install "sglang[peek]"`.'
        )


class PendingQueueTree:
    """The waiting queue as a radix tree, kept in sync by diffing membership.

    ``sync`` reconciles the tree with the queue it is given: new requests are
    inserted, departed ones removed. Reconciling observed membership (instead of
    hooking every queue mutation) tolerates every path that changes the queue:
    arrivals, admission, aborts and retraction. A retracted request that comes
    back is a departure followed by a new arrival, so its tokens are re-read.
    """

    def __init__(self) -> None:
        _require_peek("--schedule-policy peek-lpm")
        self.tree = _PendingTree()
        self._rid_to_int: Dict[str, int] = {}
        self._next_int = 0
        self._held: Set[str] = set()

    def __len__(self) -> int:
        return len(self._held)

    def rid_int(self, rid: str) -> int:
        """The tree's integer id for a request currently held."""
        return self._rid_to_int[rid]

    def sync(self, waiting_queue: Iterable[Req]) -> None:
        current: Set[str] = set()
        inserted = False
        for req in waiting_queue:
            if req.rid in current:
                continue
            current.add(req.rid)
            if req.rid not in self._held:
                self._insert(req)
                inserted = True
        # With no arrival, current is a subset of the held set, so equal sizes
        # mean nothing departed either.
        if inserted or len(current) != len(self._held):
            for rid in self._held - current:
                self.tree.discard(self._rid_to_int.pop(rid))
        self._held = current

    def _insert(self, req: Req) -> None:
        rid_int = self._next_int
        self._next_int += 1
        self._rid_to_int[req.rid] = rid_int
        origin, output = req.origin_input_ids, req.output_ids
        if (
            type(origin) is array
            and origin.typecode == "q"
            and (not output or (type(output) is array and output.typecode == "q"))
        ):
            # Hand the int64 buffers to Rust (one copy each) rather than build a
            # Python list of every prompt token.
            self.tree.insert_i64_bytes(
                rid_int, origin.tobytes(), output.tobytes() if output else b""
            )
        else:
            self.tree.insert(rid_int, list(origin) + list(output or ()))
