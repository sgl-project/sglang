# SPDX-License-Identifier: Apache-2.0
"""Bounded, owner-thread eviction exclusion leases."""

from collections import OrderedDict
from dataclasses import dataclass

import msgspec
from sglang.srt.managers.kv_control.contracts import (
    ClaimState,
    ControlError,
    ExecutionUpdate,
    Status,
)


@dataclass
class _Lease:
    state: ClaimState
    deadline: float | None = None


class ProtectionLeases:
    def __init__(
        self,
        *,
        clock,
        unpin,
        max_claims,
        max_records,
        retention_seconds,
        waiting_queue=(),
        handoff_timeout=0,
        handoff=None,
    ):
        self.clock = clock
        self.unpin = unpin
        self.max_claims = max_claims
        self.max_records = max_records
        self.retention = retention_seconds
        self.waiting_queue = waiting_queue
        self.handoff_timeout = handoff_timeout
        self.handoff = handoff
        self.waiters = {}
        self.handoffs = 0
        self.handoff_timeouts = 0
        self.retired: OrderedDict[tuple[str, str], _Lease] = OrderedDict()
        self.active: dict[tuple[str, str], _Lease] = {}
        self.next_deadline: float | None = None

    def _schedule(self):
        deadlines = [lease.deadline for lease in self.active.values()]
        deadlines.extend(deadline for _, deadline in self.waiters.values())
        self.next_deadline = min(deadlines, default=None)

    def _retire(self, key, state):
        lease = self.active.pop(key, None)
        if lease is not None:
            # Ownership can move to a queued request without extending the
            # caller's claim. Only expiry permits a handoff, never cancellation.
            waiter = None
            if state == "expired" and self.handoff and self.waiting_queue:
                ticket = object()
                waiter = self.handoff(key, ticket)
            if waiter is None:
                self.unpin(key)
            else:
                self.handoffs += 1
                self.waiters[ticket] = waiter, self.clock() + self.handoff_timeout
        else:
            lease = self.retired[key]
        lease.deadline = None
        lease.state = msgspec.structs.replace(
            lease.state,
            state=state,
            actual_scope=(),
            effective_protection=None,
            tombstone=True,
        )

        self._remember(key, lease)

    def _remember(self, key, lease):
        lease.deadline = self.clock() + self.retention
        self.retired[key] = lease
        self.retired.move_to_end(key)

    def _prune(self):
        now = self.clock()
        while self.retired and next(iter(self.retired.values())).deadline <= now:
            self.retired.popitem(last=False)

    def progress(self):
        deadline = self.next_deadline
        if deadline is None:
            return
        now = self.clock()
        changed = False
        if self.waiters:
            for ticket, (req, until) in tuple(self.waiters.items()):
                queued = req in self.waiting_queue
                if now >= until or not queued:
                    if queued:
                        self.handoff_timeouts += 1
                    self.unpin(ticket)
                    del self.waiters[ticket]
                    changed = True
        if now < deadline:
            if changed:
                self._schedule()
            return
        for key, lease in tuple(self.active.items()):
            if lease.deadline <= now:
                self._retire(key, "expired")
        self._schedule()

    def invalidate(self):
        for ticket in self.waiters:
            self.unpin(ticket)
        self.waiters.clear()
        for key in tuple(self.active):
            self._retire(key, "invalidated")
        self._schedule()

    def get(self, *, caller_id, claim_id):
        self._prune()
        lease = self.active.get((caller_id, claim_id)) or self.retired.get(
            (caller_id, claim_id)
        )
        if lease is None:
            raise ControlError("missing", "Unknown PIN claim")
        return msgspec.structs.replace(
            lease.state,
            remaining_ttl=max(0, lease.deadline - self.clock())
            if lease.state.state == "active"
            else None,
        )

    def apply(self, ref, payload, prepare, pin):
        context = ref.context
        key = context.caller_id, payload.claim_id
        self._prune()
        old = self.active.get(key) or self.retired.get(key)
        if old is not None and old.state.revision >= payload.revision:
            raise ControlError("stale_revision", "PIN revision must increase")
        # Reserve room for each future release. Never evict a live revision fence.
        if old is None and len(self.active) + len(self.retired) >= self.max_records:
            raise ControlError("capacity", "PIN replay capacity exhausted")
        if payload.mode == "acquire":
            if old is not None:
                raise ControlError(
                    "claim_conflict", "Use a fresh claim ID to acquire a PIN"
                )
            if len(self.active) + len(self.waiters) >= self.max_claims:
                raise ControlError("capacity", "Active PIN limit reached")
            anchor, outcome = prepare()
            pin(key, anchor)
            lease = _Lease(
                ClaimState(
                    caller_id=key[0],
                    claim_id=key[1],
                    task_incarnation=key[0],
                    revision=payload.revision,
                    state="active",
                    owner_epoch=context.engine_epoch,
                    effective_protection="eviction_exclusion",
                    actual_scope=outcome if isinstance(outcome, tuple) else (outcome,),
                    location=msgspec.structs.replace(
                        payload.location, engine_id=context.engine_id
                    ),
                ),
                self.clock() + payload.ttl_seconds,
            )
            self.active[key] = lease
        elif payload.mode == "renew":
            if key not in self.active:
                raise ControlError("missing", "PIN claim is no longer active")
            old.deadline = self.clock() + payload.ttl_seconds
            old.state = msgspec.structs.replace(old.state, revision=payload.revision)
        else:
            if old is None:
                self._remember(
                    key,
                    _Lease(
                        ClaimState(
                            caller_id=key[0],
                            claim_id=key[1],
                            task_incarnation=key[0],
                            revision=payload.revision,
                            state="released",
                            owner_epoch=context.engine_epoch,
                            tombstone=True,
                        )
                    ),
                )
            else:
                self._retire(key, "released")
                old.state = msgspec.structs.replace(
                    old.state, revision=payload.revision
                )
        self._schedule()
        claim = self.get(caller_id=key[0], claim_id=key[1])
        return ExecutionUpdate(
            status=Status.COMPLETED,
            quiescent=True,
            completed_steps=(
                "protection_released"
                if payload.mode == "release"
                else "protection_active",
            ),
            target_outcomes=claim.actual_scope,
        ), claim
