"""Gate 2a: Executable state-machine trace conformance checker matching scheduler_kv_lifecycle.qnt."""

from __future__ import annotations

import enum
from typing import Dict, Set


class ReqState(str, enum.Enum):
    WAITING = "waiting"
    CHUNKING = "chunking"
    DECODING = "decoding"
    RETRACTED = "retracted"
    FINISHED = "finished"
    ABORTED = "aborted"


class PageState(str, enum.Enum):
    FREE = "free"
    LOAD_RESERVED = "load_reserved"
    BOUND_ACTIVE = "bound_active"
    CACHED_EVICTABLE = "cached_evictable"
    PENDING_SETTLE = "pending_settle"


class TraceConformanceError(RuntimeError):
    """Raised when an execution trace violates the Quint/TLA+ state-machine specification."""

    def __init__(self, invariant: str, step: int, detail: str) -> None:
        super().__init__(f"[{invariant} @ step {step}] {detail}")
        self.invariant = invariant
        self.step = step
        self.detail = detail


class LifecycleTraceValidator:
    """Validates concrete scheduler and allocator transitions against formal lifecycle invariants."""

    def __init__(
        self,
        num_pages: int,
        mamba_slot_capacity: int,
        max_retracts_without_progress: int = 2,
    ) -> None:
        self.num_pages = num_pages
        self.mamba_slot_capacity = mamba_slot_capacity
        self.max_retracts_without_progress = max_retracts_without_progress
        self.step: int = 0
        self.launched_step: int = 0
        self.processed_step: int = 0
        self.page_state: Dict[int, PageState] = {
            p: PageState.FREE for p in range(self.num_pages)
        }
        self.lock_ref: Dict[int, int] = {p: 0 for p in range(self.num_pages)}
        self.unsettled_step: Dict[int, int] = {p: 0 for p in range(self.num_pages)}
        self.req_state: Dict[str, ReqState] = {}
        self.req_pages: Dict[str, Set[int]] = {}
        self.req_mamba_slots: Dict[str, int] = {}
        self.req_retracts_since_progress: Dict[str, int] = {}
        self.mamba_slots_used: int = 0

    def _fail(self, invariant: str, detail: str) -> None:
        raise TraceConformanceError(invariant, self.step, detail)

    def _check_page_id(self, page: int) -> None:
        if page < 0 or page >= self.num_pages:
            self._fail("PageBounds", f"page index {page} outside [0, {self.num_pages})")

    def arrive_req(self, rid: str) -> None:
        if rid in self.req_state:
            self._fail("UniqueReqId", f"duplicate arrival for {rid}")
        self.req_state[rid] = ReqState.WAITING
        self.req_pages[rid] = set()
        self.req_mamba_slots[rid] = 0
        self.req_retracts_since_progress[rid] = 0

    def reserve_load_page(self, page: int) -> None:
        self._check_page_id(page)
        st = self.page_state[page]
        if (
            st == PageState.PENDING_SETTLE
            and self.processed_step < self.unsettled_step[page]
        ):
            self._fail(
                "PendingSettleSafety",
                f"page {page} reserved for load before step {self.unsettled_step[page]} settled "
                f"(processed={self.processed_step})",
            )
        if st not in (PageState.FREE, PageState.PENDING_SETTLE):
            self._fail(
                "ReservationDiscipline",
                f"cannot reserve page {page} in state {st.value}",
            )
        self.page_state[page] = PageState.LOAD_RESERVED

    def unfix_load_page(self, page: int) -> None:
        self._check_page_id(page)
        if self.page_state[page] != PageState.LOAD_RESERVED:
            self._fail(
                "ReservationDiscipline",
                f"unfix called on page {page} in state {self.page_state[page].value}",
            )
        self.page_state[page] = PageState.FREE

    def alloc_page_to_req(self, rid: str, page: int) -> None:
        self._check_page_id(page)
        st = self.page_state[page]
        if (
            st == PageState.PENDING_SETTLE
            and self.processed_step < self.unsettled_step[page]
        ):
            self._fail(
                "PendingSettleSafety",
                f"page {page} reused by {rid} while pending on unsettled step "
                f"{self.unsettled_step[page]} (processed={self.processed_step})",
            )
        if st not in (
            PageState.FREE,
            PageState.LOAD_RESERVED,
            PageState.PENDING_SETTLE,
        ):
            self._fail(
                "FreeOfBoundPage",
                f"cannot allocate page {page} in state {st.value} to {rid}",
            )
        self.page_state[page] = PageState.BOUND_ACTIVE
        self.req_pages[rid].add(page)

    def inc_lock(self, page: int) -> None:
        self._check_page_id(page)
        if self.page_state[page] not in (
            PageState.BOUND_ACTIVE,
            PageState.CACHED_EVICTABLE,
        ):
            self._fail(
                "LockImmunity",
                f"cannot lock page {page} in state {self.page_state[page].value}",
            )
        self.lock_ref[page] += 1

    def dec_lock(self, page: int) -> None:
        self._check_page_id(page)
        if self.lock_ref[page] <= 0:
            self._fail("LockImmunity", f"lock_ref underflow on page {page}")
        self.lock_ref[page] -= 1

    def insert_cached_page(self, page: int) -> None:
        self._check_page_id(page)
        if self.page_state[page] not in (
            PageState.BOUND_ACTIVE,
            PageState.CACHED_EVICTABLE,
        ):
            self._fail(
                "CacheTransition",
                f"page {page} cached from illegal state {self.page_state[page].value}",
            )
        self.page_state[page] = PageState.CACHED_EVICTABLE

    def evict_cached_page(self, page: int, *, current_unsettled_step: int) -> None:
        self._check_page_id(page)
        if self.lock_ref[page] > 0:
            self._fail(
                "LockImmunity",
                f"evicted locked page {page} with lock_ref={self.lock_ref[page]}",
            )
        if self.page_state[page] != PageState.CACHED_EVICTABLE:
            self._fail(
                "EvictionState",
                f"evicted page {page} in state {self.page_state[page].value}",
            )
        if current_unsettled_step > self.processed_step:
            self.page_state[page] = PageState.PENDING_SETTLE
            self.unsettled_step[page] = current_unsettled_step
        else:
            self.page_state[page] = PageState.FREE

    def free_owner_page(self, page: int, *, current_unsettled_step: int) -> None:
        self._check_page_id(page)
        if self.page_state[page] == PageState.LOAD_RESERVED:
            self._fail(
                "FreeOutsideReservation",
                f"owner free called on load-reserved page {page} before unfix",
            )
        if self.lock_ref[page] > 0:
            self._fail(
                "LockImmunity",
                f"freed locked page {page} with lock_ref={self.lock_ref[page]}",
            )
        if self.page_state[page] not in (
            PageState.BOUND_ACTIVE,
            PageState.CACHED_EVICTABLE,
        ):
            self._fail(
                "FreeOfBoundPage",
                f"double or invalid free of page {page} in state {self.page_state[page].value}",
            )
        if current_unsettled_step > self.processed_step:
            self.page_state[page] = PageState.PENDING_SETTLE
            self.unsettled_step[page] = current_unsettled_step
        else:
            self.page_state[page] = PageState.FREE

    def settle_pending_through(self, settled_step: int) -> None:
        if settled_step > self.processed_step:
            self.processed_step = settled_step
        for p, st in self.page_state.items():
            if (
                st == PageState.PENDING_SETTLE
                and self.unsettled_step[p] <= self.processed_step
            ):
                self.page_state[p] = PageState.FREE

    def alloc_mamba_slots(self, rid: str, count: int) -> None:
        if count < 0 or self.mamba_slots_used + count > self.mamba_slot_capacity:
            self._fail(
                "MambaSlotBounds",
                f"Mamba slot overflow for {rid}: used={self.mamba_slots_used}, add={count}, "
                f"cap={self.mamba_slot_capacity}",
            )
        self.mamba_slots_used += count
        self.req_mamba_slots[rid] += count

    def free_mamba_slots(self, rid: str, count: int) -> None:
        if count < 0 or count > self.req_mamba_slots.get(rid, 0):
            self._fail(
                "MambaSlotBounds",
                f"invalid Mamba slot free of {count} for {rid} "
                f"(held={self.req_mamba_slots.get(rid, 0)})",
            )
        self.mamba_slots_used -= count
        self.req_mamba_slots[rid] -= count

    def record_forward_launch(self) -> int:
        self.step += 1
        self.launched_step = self.step
        return self.launched_step

    def record_req_progress(self, rid: str, new_state: ReqState) -> None:
        st = self.req_state.get(rid)
        if st in (ReqState.FINISHED, ReqState.ABORTED):
            self._fail("ReqLifecycle", f"progress recorded on ended request {rid}")
        self.req_state[rid] = new_state

    def record_decode_token_committed(self, rid: str) -> None:
        # Only a committed decode token resets the retraction-thrash counter.
        self.req_retracts_since_progress[rid] = 0

    def record_req_retract(self, rid: str) -> None:
        st = self.req_state.get(rid)
        if st not in (ReqState.DECODING, ReqState.CHUNKING):
            self._fail("ReqLifecycle", f"cannot retract {rid} from state {st}")
        self.req_state[rid] = ReqState.RETRACTED
        self.req_pages[rid].clear()
        self.req_retracts_since_progress[rid] += 1
        if self.req_retracts_since_progress[rid] > self.max_retracts_without_progress:
            self._fail(
                "BoundedRetractionLivelock",
                f"{rid} retracted {self.req_retracts_since_progress[rid]} times without "
                f"sustained decode progress",
            )

    def end_req(self, rid: str, *, aborted: bool = False) -> None:
        self.req_state[rid] = ReqState.ABORTED if aborted else ReqState.FINISHED
        self.req_pages[rid].clear()

    def check_idle_invariants(self) -> None:
        active_reqs = [
            rid
            for rid, st in self.req_state.items()
            if st not in (ReqState.FINISHED, ReqState.ABORTED)
        ]
        if active_reqs:
            return
        if self.mamba_slots_used != 0:
            self._fail(
                "ZeroIdleLeak",
                f"leaked {self.mamba_slots_used} Mamba state slots at engine idle",
            )
        leaked_locks = [p for p, ref in self.lock_ref.items() if ref != 0]
        if leaked_locks:
            self._fail(
                "ZeroIdleLeak",
                f"leaked non-zero lock_ref at idle on pages {leaked_locks}",
            )
        leaked_pages = [
            p
            for p, st in self.page_state.items()
            if st in (PageState.BOUND_ACTIVE, PageState.LOAD_RESERVED)
        ]
        if leaked_pages:
            self._fail(
                "ZeroIdleLeak",
                f"leaked active or load-reserved pages at idle: {leaked_pages}",
            )
