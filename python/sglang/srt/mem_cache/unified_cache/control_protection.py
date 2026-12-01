# SPDX-License-Identifier: Apache-2.0
"""Synchronous local L2 PIN execution and claim state."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

import msgspec
from sglang.srt.environ import envs
from sglang.srt.managers.kv_control.contracts import (
    ClaimState,
    ControlError,
    ExecutionUpdate,
    Location,
    OperationRef,
    Pin,
    PublicLocation,
    Seconds,
    Status,
    TargetOutcome,
    Value,
)
from sglang.srt.managers.kv_control.protection import (
    HostPrefix,
    ProtectionKey,
    ProtectionRegistry,
    ProtectionSnapshot,
)

if TYPE_CHECKING:
    from sglang.srt.managers.kv_control.contracts import ResolvedTarget
    from sglang.srt.mem_cache.unified_cache.kv_control_adapter import (
        UnifiedCacheExecutor,
    )

Budget = Annotated[int, msgspec.Meta(ge=1, le=1 << 24)]


class ProtectionLimits(Value):
    max_claims: Budget = 1024
    max_records: Budget = 4096
    max_protected_tokens: Budget = 65536
    max_scope_tokens: Budget = 65536
    max_scope_prefixes: Budget = 256
    max_ttl_seconds: Seconds = 86400.0 * 365


class HostCacheProtection:
    def __init__(
        self,
        executor: UnifiedCacheExecutor,
        *,
        limits: ProtectionLimits,
        clock: Callable[[], float],
        max_result_targets: int,
        prepare_shards=None,
    ):
        self.executor = executor
        self.clock = clock
        self._max_result_targets = min(
            max_result_targets, executor.config.max_result_targets
        )
        self.registry = ProtectionRegistry(
            executor.cache,
            engine_id=executor.engine_id,
            engine_epoch=executor.engine_epoch,
            namespace=executor.config.namespace,
            clock=clock,
            prepare_shards=prepare_shards,
            **msgspec.structs.asdict(limits),
        )
        executor.control_state.host_priorities = self.registry.priorities
        self._root = executor.core.root_node
        self._deadline = None

    @property
    def next_deadline(self) -> float | None:
        return self._deadline

    @property
    def has_background_work(self) -> bool:
        return self._deadline is not None

    def state(self, snapshot: ProtectionSnapshot) -> ClaimState:
        remaining = None
        if snapshot.state == "active" and snapshot.expires_at is not None:
            remaining = snapshot.expires_at - self.clock()
            if remaining <= 0:
                snapshot = self.registry.get(snapshot.key)
                remaining = None
        active = snapshot.state == "active"
        return ClaimState(
            caller_id=snapshot.key.caller_id,
            task_incarnation="caller",
            claim_id=snapshot.key.claim_id,
            revision=snapshot.revision,
            state=snapshot.state,
            owner_epoch=snapshot.engine_epoch,
            tombstone=not active,
            effective_protection=(
                "eviction_exclusion"
                if remaining is not None
                else "eviction_priority"
                if active and snapshot.priority is not None
                else None
            ),
            remaining_ttl=remaining,
            priority=snapshot.priority,
            actual_scope=snapshot.actual_scope,
            location=PublicLocation(tier="host", engine_id=self.executor.engine_id),
        )

    def get(self, *, caller_id: str, claim_id: str) -> ClaimState:
        snapshot = self.registry.get(
            ProtectionKey(caller_id=caller_id, claim_id=claim_id)
        )
        if snapshot is None:
            raise ControlError(
                "missing", "Protection claim is not recorded in this epoch"
            )
        self._deadline = self.registry.next_deadline
        return self.state(snapshot)

    def progress(self, *, limit=64):
        reset = self.executor.core.root_node is not self._root
        if not reset and (self._deadline is None or self.clock() < self._deadline):
            return
        self.registry.expire(limit=limit)
        self._deadline = self.registry.next_deadline
        self._root = self.executor.core.root_node

    def invalidate(self, *, reason):
        self.registry.invalidate(reason=reason)
        self._deadline = self.registry.next_deadline

    def host_evicted(self, values):
        page_size = self.executor.core.page_size
        pages = (page for value in values for page in value[::page_size].tolist())
        self.registry.host_evicted(pages)
        self._deadline = self.registry.next_deadline

    def _prefixes(self, scope):
        self.executor._check(scope)
        end = scope.requested.end_token
        if scope.requested.start_token or end % self.executor.core.page_size:
            raise ControlError(
                "unsupported", "L2 PIN requires an exact page-aligned whole prefix"
            )
        compatibility = self.executor._compatibility(scope.content)
        return (
            HostPrefix(
                token_ids=scope.content.token_ids[:end],
                cache_salt=compatibility.cache_salt,
            ),
        )

    def outcomes(self, scope, *, status, code="", reason="", step=None):
        return (
            TargetOutcome(
                coverage=msgspec.structs.replace(scope.requested, component="full"),
                status=status,
                code=code,
                reason=reason,
                location=Location(tier="host", engine_id=self.executor.engine_id),
                completed_steps=(step,) if step else (),
            ),
        )

    def start(
        self, *, ref: OperationRef, payload: Pin, scope: ResolvedTarget | None
    ) -> tuple[ExecutionUpdate, ClaimState | None]:
        key = ProtectionKey(caller_id=ref.context.caller_id, claim_id=payload.claim_id)
        try:
            if payload.mode == "acquire":
                if scope is None:
                    raise ControlError(
                        "missing", "PIN acquire requires a resolved complete prefix"
                    )
                snapshot = self.registry.acquire(
                    key=key,
                    revision=payload.revision,
                    prefixes=self._prefixes(scope),
                    actual_scope=self.outcomes(
                        scope, status=Status.COMPLETED, step="protection_active"
                    ),
                    ttl_seconds=payload.ttl_seconds,
                    priority=payload.priority,
                )
            elif payload.mode == "renew":
                snapshot = self.registry.renew(
                    key=key,
                    revision=payload.revision,
                    ttl_seconds=payload.ttl_seconds,
                    priority=payload.priority,
                )
            else:
                snapshot = self.registry.release(key=key, revision=payload.revision)
            state = self.state(snapshot)
            self._deadline = self.registry.next_deadline
            outcomes = (
                snapshot.actual_scope
                if payload.mode == "acquire" and snapshot.state == "active"
                else ()
            )
            step = (
                "protection_active"
                if snapshot.state == "active"
                else "protection_" + snapshot.state
            )
            return ExecutionUpdate(
                status=Status.COMPLETED,
                quiescent=True,
                completed_steps=(step,),
                target_outcomes=outcomes,
            ), state
        except ControlError as error:
            status = {
                "missing": Status.MISSING,
                "incomplete": Status.MISSING,
                "capacity": Status.DEFERRED,
                "unsupported": Status.UNSUPPORTED,
                "unavailable": Status.DEFERRED,
            }.get(error.code, Status.REJECTED)
            outcomes = (
                self.outcomes(scope, status=status, code=error.code, reason=str(error))
                if scope
                else ()
            )
            return ExecutionUpdate(
                status=status,
                quiescent=True,
                code=error.code,
                reason=str(error),
                target_outcomes=outcomes,
            ), None


def evict_by_host_priority(
    component, num_tokens, tracker, device_frees, host_frees, cache_actions
):
    tree = component.tree_core
    ct = component.component_type
    priorities = tree.control_state.host_priorities
    reclaim_duplicates = (
        tree.is_write_back and not envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get()
    )
    if reclaim_duplicates:
        tree._reclaim_full_host_duplicates(
            num_tokens,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
            host_priorities=priorities,
        )

        def priority_key(node):
            slot = int(node.component_data[ct].host_value[0])
            priority = priorities.get(slot)
            return (priority is not None, priority or 0)

        def leaf_key(node):
            return priority_key(node), 2, component.session_ref_eviction_strategy(node)

        heap = [(leaf_key(n), n) for n in tree.evictable_host_leaves]
        if reclaim_duplicates:
            # At the same priority retain duplicate-first ordering, including
            # the existing preference to spare imminent GPU demotions.
            heap.extend(
                ((priority_key(n), tree._is_device_walk_candidate(n), i), n)
                for i, n in enumerate(tree.full_host_duplicates.values())
                if tree._can_reclaim_full_host_duplicate(n)
            )
        heapq.heapify(heap)
        while tracker[ct] < num_tokens and heap:
            _, x = heapq.heappop(heap)
            if x not in tree.evictable_host_leaves:
                if reclaim_duplicates and tree._can_reclaim_full_host_duplicate(x):
                    tree._release_full_host_duplicate(
                        x, tracker, device_frees, host_frees, cache_actions
                    )
                    tree.full_host_duplicates.pop(x.id, None)
                continue
            tree._evict_host_leaf(
                x, tracker, device_frees, host_frees, cache_actions=cache_actions
            )
            if x.parent is not None and x.parent in tree.evictable_host_leaves:
                heapq.heappush(heap, (leaf_key(x.parent), x.parent))
