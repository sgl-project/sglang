"""Track scheduler ownership until an exact cancellation can be acknowledged."""

from __future__ import annotations

import dataclasses
import heapq
import logging
import time
from collections import deque
from typing import Callable, Dict, Optional, Tuple

from sglang.srt.managers.cancellation_retirement import (
    CANCELLATION_RETIREMENT_MAX_ENTRIES,
    CANCELLATION_RETIREMENT_TTL_S,
)
from sglang.srt.managers.io_struct import (
    CancellationRetirementOutput,
    CancellationRetirementReq,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.radix_cache import RadixCache

logger = logging.getLogger(__name__)

CANCELLATION_RETIREMENT_MAX_ROUTES = 8
CANCELLATION_RETIREMENT_RETRY_S = 0.5


@dataclasses.dataclass
class _Receipt:
    cancellation_id: str
    rid: str
    request_instance_id: str
    expires_at: float
    req: Optional[Req] = None
    replies: Dict[Tuple[Optional[str], Optional[str]], CancellationRetirementReq] = (
        dataclasses.field(default_factory=dict)
    )
    status: Optional[str] = None
    reason: str = ""
    next_retry_at: float = 0.0


class CancellationRetirement:
    """Own the bounded receipt table and delivery retries for one scheduler."""

    def __init__(
        self,
        *,
        send_control_output: Callable,
        static_scope: str,
        find_target: Callable[[str, str], Optional[Req]],
        pending_chunked_abort: Callable[[], Optional[Req]],
        abort: Callable[[Req], None],
    ):
        self.send_control_output = send_control_output
        self.static_scope = static_scope
        self.find_target = find_target
        self.pending_chunked_abort = pending_chunked_abort
        self.abort = abort
        self.entries: dict[str, _Receipt] = {}
        self.pending: dict[str, _Receipt] = {}
        self.expiry: deque[tuple[float, str]] = deque()
        self.retries: list[tuple[float, str, int]] = []

    @staticmethod
    def cache_supported(cache) -> bool:
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if type(cache) not in (RadixCache, UnifiedRadixCache):
            return False
        allocator = cache.token_to_kv_pool_allocator
        # UnifiedRadixCache is also the default tree over ordinary static pools.
        # Limit receipts to the same request-row/token owners as the old tree;
        # unified arenas, recurrent state and custom allocators need other fences.
        if (
            type(cache.req_to_token_pool) is not ReqToTokenPool
            or type(allocator)
            not in (TokenToKVPoolAllocator, PagedTokenToKVPoolAllocator)
            or allocator.storage is not None
            or allocator.state is not None
        ):
            return False
        if type(cache) is RadixCache:
            return True
        if (
            type(cache) is not UnifiedRadixCache
            or set(cache.components) != {ComponentType.FULL}
            or type(cache.components[ComponentType.FULL]) is not FullComponent
            or cache.components[ComponentType.FULL].slot.family != TREE_TOKEN
            or cache.enable_session_radix_cache
            or cache.cache_controller is not None
            or cache.linker is not None
        ):
            return False
        # Custom cores may introduce owners beyond the built-in release path.
        if cache._tree_core_backend == "python":
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                UnifiedTreeCore,
            )

            return type(cache.tree_core) is UnifiedTreeCore
        if cache._tree_core_backend == "rust":
            # A live Rust core has already loaded its extension at construction.
            from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

            return type(cache.tree_core) is RustUnifiedTreeCore
        return False

    @staticmethod
    def _scope_error(req: Req) -> str:
        if (
            req.session is not None
            or req.session_id is not None
            or req.beam_group is not None
            or req.sampling_params.n != 1
            or req.multimodal_inputs is not None
            or req.input_embeds is not None
            or req.lora_id is not None
            or req.kv.holds_mamba
            or req.kv.retraction_backup is not None
            or req.kv.restore_done_event is not None
        ):
            return "unsupported_request_ownership"
        return ""

    def _reply(
        self, recv_req: CancellationRetirementReq, status: str, reason: str = ""
    ) -> bool:
        try:
            self.send_control_output(
                CancellationRetirementOutput(
                    rid=recv_req.rid,
                    cancellation_id=recv_req.cancellation_id,
                    request_instance_id=recv_req.request_instance_id,
                    status=status,
                    reason=reason,
                ),
                recv_req,
            )
            return True
        except Exception:
            # A lost optional receipt must not interrupt inference. Keep the
            # route so a later scheduler step can redeliver the cached result.
            logger.warning(
                "Failed to send cancellation retirement receipt", exc_info=True
            )
            return False

    def _schedule_retry(self, entry: _Receipt, due_at: float) -> None:
        entry.next_retry_at = due_at
        heapq.heappush(
            self.retries,
            (due_at, entry.cancellation_id, id(entry)),
        )

    def _complete(self, entry: _Receipt, status: str, reason: str = "") -> None:
        now = time.monotonic()
        entry.status, entry.reason = status, reason
        entry.req = None
        self.pending.pop(entry.cancellation_id, None)
        replies, entry.replies = entry.replies, {}
        for route, recv_req in replies.items():
            if not self._reply(recv_req, status, reason):
                entry.replies[route] = recv_req
        if entry.replies and now < entry.expires_at:
            self._schedule_retry(entry, now + CANCELLATION_RETIREMENT_RETRY_S)

    def _check(self, entry: _Receipt, now: float) -> None:
        if entry.status is not None:
            return
        if now >= entry.expires_at:
            self._complete(entry, "unknown", "receipt_expired")
            return
        req = entry.req
        if req is None or not (
            (req.finished() or req.retraction_aborted)
            and req.inflight_steps == 0
            and req.penalty_index is None
            and not req.kv.holds_kv
            and not req.kv.holds_mamba
            and req.kv.is_kv_released
            and req.lock is None
        ):
            return
        if req.owner_list is None and self.pending_chunked_abort() is not req:
            self._complete(entry, "retired")

    def poll(self) -> None:
        """Poll only pending entries, due reply retries and due expiry."""
        if not self.entries:
            return
        entries = self.entries
        now = time.monotonic()

        # Equal lifetimes make admission order expiry order. Finishing a slow
        # request or replaying a reply must not extend its capacity reservation.
        while self.expiry and self.expiry[0][0] <= now:
            _, operation = self.expiry.popleft()
            entry = entries.pop(operation)
            if entry.status is None:
                self._complete(entry, "unknown", "receipt_expired")
            entry.replies.clear()

        retries = self.retries
        while retries and retries[0][0] <= now:
            due_at, operation, entry_id = heapq.heappop(retries)
            entry = entries.get(operation)
            if (
                entry is None
                or id(entry) != entry_id
                or entry.status is None
                or not entry.replies
                or entry.next_retry_at != due_at
            ):
                continue
            for route, recv_req in list(entry.replies.items()):
                if self._reply(recv_req, entry.status, entry.reason):
                    entry.replies.pop(route, None)
            if entry.replies:
                self._schedule_retry(entry, now + CANCELLATION_RETIREMENT_RETRY_S)

        if self.pending:
            for entry in list(self.pending.values()):
                self._check(entry, now)

    def handle(self, recv_req: CancellationRetirementReq) -> None:
        """Cancel one captured request instance, then observe its retirement."""
        if self.static_scope:
            self._reply(recv_req, "unsupported", self.static_scope)
            return
        self.poll()
        entries = self.entries
        target_rid = (
            recv_req.rid if recv_req.target_rid is None else recv_req.target_rid
        )
        # An IPC worker may have multiple concurrent control correlations.
        route = (recv_req.http_worker_ipc, recv_req.rid)
        if (entry := entries.get(recv_req.cancellation_id)) is not None:
            if (entry.rid, entry.request_instance_id) != (
                target_rid,
                recv_req.request_instance_id,
            ):
                self._reply(recv_req, "unknown", "operation_conflict")
            elif entry.status is not None:
                if self._reply(recv_req, entry.status, entry.reason):
                    entry.replies.pop(route, None)
                elif (
                    route in entry.replies
                    or len(entry.replies) < CANCELLATION_RETIREMENT_MAX_ROUTES
                ):
                    # Reuse the existing retry queue without extending the
                    # receipt TTL or postponing other outstanding deliveries.
                    if not entry.replies:
                        self._schedule_retry(
                            entry,
                            time.monotonic() + CANCELLATION_RETIREMENT_RETRY_S,
                        )
                    entry.replies[route] = recv_req
            elif (
                route in entry.replies
                or len(entry.replies) < CANCELLATION_RETIREMENT_MAX_ROUTES
            ):
                entry.replies[route] = recv_req
            else:
                self._reply(recv_req, "unknown", "too_many_waiters")
            return
        if len(entries) >= CANCELLATION_RETIREMENT_MAX_ENTRIES:
            # Preserve completed bindings and any pending receipt deliveries.
            self._reply(recv_req, "unknown", "receipt_capacity")
            return
        entry = _Receipt(
            cancellation_id=recv_req.cancellation_id,
            rid=target_rid,
            request_instance_id=recv_req.request_instance_id,
            expires_at=time.monotonic() + CANCELLATION_RETIREMENT_TTL_S,
            replies={route: recv_req},
        )
        entries[recv_req.cancellation_id] = entry
        self.expiry.append((entry.expires_at, entry.cancellation_id))
        self.pending[recv_req.cancellation_id] = entry
        req = self.find_target(target_rid, recv_req.request_instance_id)
        if req is None:
            self._complete(entry, "unknown", "request_instance_not_found")
            return
        allowed = {
            ListKind.WAITING,
            ListKind.CHUNKED,
            ListKind.DECODING,
            ListKind.PREFILL_LAUNCHED,
        }
        owner_kind = req.owner_list.kind if req.owner_list is not None else None
        if owner_kind is not None and owner_kind not in allowed:
            self._complete(entry, "unsupported", "unsupported_request_queue")
            return
        if scope_error := self._scope_error(req):
            self._complete(entry, "unsupported", scope_error)
            return
        entry.req = req
        self.abort(req)
        self._check(entry, time.monotonic())
