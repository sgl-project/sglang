# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected batch completion under immutable PLAN receipts, independent of native descriptor lifetime."""

_UNBOUND = object()


class Landing:
    """One load attempt's receipt handoff between its grant callback and QUIET landing/reset owner.

    The existing pick callback delivers one PLAN per logical request. ``bind`` precedes the native submit/grant
    call; ``accepted`` follows it. That call releases the GIL, so QUIET can arrive between them. A tentative
    receipt is never reported as read. ``finish`` receives immutable indexed (ok, why) pairs only from the existing
    QUIET landing or reset-given branch; it adds no status poll or wait. Missing replies settle their exact local
    attempt without an unidentified LANDED. A later rejected receipt is reported unread under its own identity.

    The dictionaries own only receipts and result tuples, never PLANs, payload arrays or source descriptors.
    Existing CPython dict setdefault/pop operations claim completion exactly once across the two Python owners.
    No method releases the GIL before its state is published; the rank method only enqueues the claimed report.
    """
    __slots__ = ("rank", "refs", "pending", "ready")

    def __init__(self, rank, refs):
        self.rank, self.refs = rank, refs
        self.pending, self.ready = {}, {}

    def bind(self, k, receipt):
        """Before a native call can release the GIL; the existing callback supplies this receipt only once."""
        self.pending[k] = receipt

    def accepted(self, k, taken):
        """After native publication: a refused grant read nothing, regardless of the batch's eventual verdict."""
        receipt = self.pending.pop(k, None)
        if receipt is None:
            return
        if not taken:
            self.ready[k] = None
            self.rank.exec_landed_receipt(receipt, True)
            return
        self.ready[k] = receipt
        self._flush(k)

    def finish(self, outcomes):
        """The caller already owns QUIET. The first landing/reset result wins; repeated callbacks are inert."""
        result = self.ready.setdefault(None, outcomes)
        for k in range(len(result)):
            self._flush(k)

    def _flush(self, k):
        result = self.ready.get(None)
        if result is None:
            return
        receipt = self.ready.get(k, _UNBOUND)
        if receipt is _UNBOUND:
            if k not in self.pending:
                self.ready[k] = None
                self.rank.exec_landing_closed(self.refs[k][1])
        elif receipt is not None:
            self.ready[k] = None
            ok, why = result[k]
            self.rank.exec_landed_receipt(receipt, ok, why=why)
