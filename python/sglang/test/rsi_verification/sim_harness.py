"""Gate 2b: Deterministic multi-rank simulation harness, race detector, shrinker, and CPU gate."""

from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import msgspec

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.policy_sandbox import (
    DecodeRetractionSandbox,
    DecodeRetractReqView,
    WaitingQueueSandbox,
    WaitingReqView,
    make_key_waiting_ranker,
    radix_reclaim_retraction_order,
)
from sglang.srt.mem_cache.capacity import capacity_decision, observe_only_read
from sglang.srt.mem_cache.evict_policy import (
    EvictionNodeView,
    SandboxedEvictionStrategy,
)
from sglang.test.rsi_verification.trace_spec import (
    LifecycleTraceValidator,
    PageState,
    ReqState,
    TraceConformanceError,
)


class SimulationViolation(RuntimeError):
    """Raised when the deterministic multi-rank simulator detects a safety or liveness bug."""

    def __init__(self, kind: str, step: int, detail: str) -> None:
        super().__init__(f"[{kind} @ step {step}] {detail}")
        self.kind = kind
        self.step = step
        self.detail = detail


def _default_waiting_rank_key(v: WaitingReqView, now: int) -> Tuple[int, float]:
    return (
        1 if v.is_deprioritized else 0,
        v.uncached_prefill_tokens - 0.5 * max(0, now - v.arrival_processed_tokens),
    )


_DEFAULT_WAITING_RANK_FN = make_key_waiting_ranker(_default_waiting_rank_key)


def _default_evict_score(view: EvictionNodeView) -> float:
    return view.last_access_time


def _default_post_retract_ratio(decoded: int, max_new: int) -> float:
    return min(1.0, (decoded + 4) / (max_new + 1))


class SimReqSpec(msgspec.Struct, frozen=True):
    rid: str
    arrival_step: int
    prefix_group: int
    shared_prefix_pages: int
    private_prompt_pages: int
    decode_steps: int
    priority: int = 0
    abort_at_step: Optional[int] = None
    needs_host_prefetch: bool = False


class PolicyHooks(msgspec.Struct, frozen=True):
    """Pluggable policy hooks evaluated inside the deterministic multi-rank simulator."""

    waiting_rank_fn: Callable[[Tuple[WaitingReqView, ...], int], Sequence[str]] = (
        _DEFAULT_WAITING_RANK_FN
    )
    evict_score_fn: Callable[[EvictionNodeView], object] = _default_evict_score
    retraction_order_fn: Callable[[Tuple[DecodeRetractReqView, ...]], Sequence[int]] = (
        radix_reclaim_retraction_order
    )
    post_retract_new_token_ratio_fn: Callable[[int, int], float] = (
        _default_post_retract_ratio
    )
    # Fault-injection hooks for meta-verification mutant calibration.
    read_observe_only_in_admission: bool = False
    ignore_lock_ref_on_evict: bool = False
    skip_settle_before_page_reuse: bool = False
    skip_unfix_on_prefetch_cancel: bool = False
    leak_mamba_slot_on_retract: bool = False


class _SimSamplingParams(msgspec.Struct, frozen=True):
    max_new_tokens: int


class _SimNode(msgspec.Struct):
    group_id: int
    pages: List[int]
    last_access_time: float
    creation_time: float
    hit_count: int = 1
    priority: int = 0
    lock_ref: int = 0
    _tlru_history_len: int = 0
    _tlru_cached_prefix_len: int = 0

    @property
    def key(self) -> List[int]:
        return self.pages


class _SimLiveReq(msgspec.Struct):
    spec: SimReqSpec
    origin_input_ids: List[int]
    sampling_params: _SimSamplingParams
    output_ids: List[int] = []
    num_matched_prefix_tokens: int = 0
    arrival_processed_tokens: int = 0
    priority: int = 0
    routing_key: str = ""
    beam_group: Optional[object] = None
    prefix_pages: List[int] = []
    locked_from_cache: bool = False
    private_pages: List[int] = []
    reserved_prefetch_page: Optional[int] = None
    remaining_prefill_pages: int = 0
    remaining_decode_steps: int = 0
    mamba_slots: int = 0

    @property
    def rid(self) -> str:
        return self.spec.rid


class _StepDecision(msgspec.Struct, frozen=True):
    admitted_rids: Tuple[str, ...]
    decoded_rids: Tuple[str, ...]
    retracted_rids: Tuple[str, ...]
    evicted_groups: Tuple[int, ...]


class _SingleRankEngine:
    """One simulated TP/PP rank with configurable asynchronous forward settlement lag."""

    def __init__(
        self,
        *,
        rank_id: int,
        num_pages: int,
        page_size: int,
        mamba_capacity: int,
        chunk_pages: int,
        settlement_lag: int,
        hooks: PolicyHooks,
    ) -> None:
        self.rank_id = rank_id
        self.num_pages = num_pages
        self.page_size = page_size
        self.chunk_pages = chunk_pages
        self.settlement_lag = settlement_lag
        self.hooks = hooks

        self.waiting_sandbox = WaitingQueueSandbox(hooks.waiting_rank_fn, strict=True)
        self.evict_sandbox = SandboxedEvictionStrategy(
            hooks.evict_score_fn, strict=True
        )
        self.retract_sandbox = DecodeRetractionSandbox(
            hooks.retraction_order_fn, strict=True
        )
        self.validator = LifecycleTraceValidator(
            num_pages=num_pages,
            mamba_slot_capacity=mamba_capacity,
            max_retracts_without_progress=2,
        )

        self.logical_step: int = 0
        self.processed_tokens: int = 0
        # Physical device clock lags behind logical_step according to settlement_lag.
        self.device_completed_step: int = 0
        self.new_token_ratio: float = 0.5

        self.waiting: List[_SimLiveReq] = []
        self.running: List[_SimLiveReq] = []
        self.prefix_cache: Dict[int, _SimNode] = {}
        self.completed_rids: Set[str] = set()
        self.wait_steps_by_rid: Dict[str, int] = {}
        self._page_last_read_step: Dict[int, int] = {p: 0 for p in range(num_pages)}

    def enqueue(self, spec: SimReqSpec) -> None:
        prompt_tokens = (
            spec.shared_prefix_pages + spec.private_prompt_pages
        ) * self.page_size
        req = _SimLiveReq(
            spec=spec,
            origin_input_ids=[0] * prompt_tokens,
            sampling_params=_SimSamplingParams(
                max_new_tokens=max(1, spec.decode_steps)
            ),
            arrival_processed_tokens=self.processed_tokens,
            priority=spec.priority,
            remaining_prefill_pages=spec.shared_prefix_pages
            + spec.private_prompt_pages,
            remaining_decode_steps=max(1, spec.decode_steps),
        )
        self.validator.arrive_req(spec.rid)
        self.waiting.append(req)
        self.wait_steps_by_rid[spec.rid] = 0

    @property
    def rid_set_active(self) -> bool:
        return bool(self.waiting or self.running)

    def _free_and_pending_pages(self) -> List[int]:
        return [
            p
            for p, st in self.validator.page_state.items()
            if st in (PageState.FREE, PageState.PENDING_SETTLE)
        ]

    def _settle_if_needed(self, pages: Sequence[int]) -> None:
        if self.hooks.skip_settle_before_page_reuse:
            return
        max_needed = 0
        for p in pages:
            if self.validator.page_state[p] == PageState.PENDING_SETTLE:
                max_needed = max(max_needed, self.validator.unsettled_step[p])
        if max_needed > self.device_completed_step:
            # Explicit stream wait settles all forwards up to max_needed.
            self.device_completed_step = max_needed
            self.validator.settle_pending_through(self.device_completed_step)

    def _evict_until(self, needed_pages: int) -> List[int]:
        evicted_groups: List[int] = []
        while len(self._free_and_pending_pages()) < needed_pages:
            candidates = [
                node
                for node in self.prefix_cache.values()
                if self.hooks.ignore_lock_ref_on_evict or node.lock_ref == 0
            ]
            if not candidates:
                break
            candidates.sort(
                key=lambda n: (self.evict_sandbox.get_priority(n), n.group_id)  # type: ignore[arg-type]
            )
            victim = candidates[0]
            evicted_groups.append(victim.group_id)
            for p in victim.pages:
                self.validator.evict_cached_page(
                    p, current_unsettled_step=self.validator.launched_step
                )
            del self.prefix_cache[victim.group_id]
        return evicted_groups

    def _take_pages(self, rid: str, count: int) -> List[int]:
        avail = self._free_and_pending_pages()
        chosen = avail[:count]
        self._settle_if_needed(chosen)
        for p in chosen:
            if self._page_last_read_step[p] > self.device_completed_step:
                raise SimulationViolation(
                    "unordered_overlap",
                    self.logical_step,
                    f"rank {self.rank_id}: page {p} overwritten at device_step="
                    f"{self.device_completed_step} while read by forward {self._page_last_read_step[p]}",
                )
            self.validator.alloc_page_to_req(rid, p)
        return chosen

    def _release_req_resources(self, req: _SimLiveReq, *, cache_prefix: bool) -> None:
        if req.reserved_prefetch_page is not None:
            p = req.reserved_prefetch_page
            req.reserved_prefetch_page = None
            if not self.hooks.skip_unfix_on_prefetch_cancel:
                self.validator.unfix_load_page(p)
            else:
                self.validator.free_owner_page(
                    p, current_unsettled_step=self.validator.launched_step
                )

        grp = req.spec.prefix_group
        if req.prefix_pages:
            if req.locked_from_cache:
                req.locked_from_cache = False
                if grp in self.prefix_cache:
                    node = self.prefix_cache[grp]
                    node.lock_ref -= 1
                    for p in node.pages:
                        self.validator.dec_lock(p)
            elif (
                grp not in self.prefix_cache
                and cache_prefix
                and req.remaining_prefill_pages == 0
            ):
                for p in req.prefix_pages:
                    self.validator.insert_cached_page(p)
                self.prefix_cache[grp] = _SimNode(
                    group_id=grp,
                    pages=list(req.prefix_pages),
                    last_access_time=float(self.logical_step),
                    creation_time=float(self.logical_step),
                    hit_count=1,
                    priority=req.priority,
                    lock_ref=0,
                )
            else:
                for p in req.prefix_pages:
                    self.validator.free_owner_page(
                        p, current_unsettled_step=self.validator.launched_step
                    )
            req.prefix_pages.clear()

        for p in req.private_pages:
            self.validator.free_owner_page(
                p, current_unsettled_step=self.validator.launched_step
            )
        req.private_pages.clear()

        if req.mamba_slots > 0:
            self.validator.free_mamba_slots(req.spec.rid, req.mamba_slots)
            req.mamba_slots = 0

    @capacity_decision
    def _admit_waiting(self) -> Tuple[List[str], List[int]]:
        if self.hooks.read_observe_only_in_admission:
            observe_only_read("SharedArena.available_size")

        for req in self.waiting:
            node = self.prefix_cache.get(req.spec.prefix_group)
            if node is not None and not req.prefix_pages:
                req.num_matched_prefix_tokens = len(node.pages) * self.page_size
            elif node is None and not req.prefix_pages:
                req.num_matched_prefix_tokens = 0

        in_flight_chunked = [
            r
            for r in self.waiting
            if (r.locked_from_cache or r.private_pages)
            and r.remaining_prefill_pages > 0
        ]
        fresh_waiting = [
            r
            for r in self.waiting
            if not (
                (r.locked_from_cache or r.private_pages)
                and r.remaining_prefill_pages > 0
            )
        ]
        ranked_fresh = self.waiting_sandbox.rank(
            fresh_waiting, processed_tokens=self.processed_tokens
        )
        # Active chunked request must finish before new prefills take its room.
        self.waiting = in_flight_chunked + ranked_fresh

        admitted: List[str] = []
        evicted: List[int] = []
        remaining_waiting: List[_SimLiveReq] = []

        # Speculatively reserve one host-prefetch page for the second waiting item if idle room exists.
        for idx, req in enumerate(self.waiting):
            if (
                idx > 0
                and req.spec.needs_host_prefetch
                and req.reserved_prefetch_page is None
            ):
                free_now = [
                    p
                    for p, st in self.validator.page_state.items()
                    if st == PageState.FREE
                ]
                if len(free_now) > 4:
                    p = free_now[0]
                    self.validator.reserve_load_page(p)
                    req.reserved_prefetch_page = p

        for req in self.waiting:
            if (
                req.mamba_slots == 0
                and self.validator.mamba_slots_used
                >= self.validator.mamba_slot_capacity
            ):
                remaining_waiting.append(req)
                continue

            node = self.prefix_cache.get(req.spec.prefix_group)
            cached_pages = (
                len(node.pages) if (node is not None and not req.prefix_pages) else 0
            )
            uncached_need = max(0, req.remaining_prefill_pages - cached_pages)
            step_pages = (
                min(self.chunk_pages, max(1, uncached_need)) if uncached_need > 0 else 0
            )
            running_offset = int(
                math.ceil(
                    sum(r.remaining_decode_steps for r in self.running)
                    * self.new_token_ratio
                )
            )
            self_decode_reserve = int(
                math.ceil(req.remaining_decode_steps * self.new_token_ratio)
            )
            reserve_target = step_pages + running_offset + min(2, self_decode_reserve)

            # Cancel any speculative prefetch held by lower-priority waiting requests before eviction.
            if len(self._free_and_pending_pages()) < reserve_target:
                for other in self.waiting:
                    if other is not req and other.reserved_prefetch_page is not None:
                        p = other.reserved_prefetch_page
                        other.reserved_prefetch_page = None
                        if not self.hooks.skip_unfix_on_prefetch_cancel:
                            self.validator.unfix_load_page(p)
                        else:
                            self.validator.free_owner_page(
                                p, current_unsettled_step=self.validator.launched_step
                            )
                evicted.extend(self._evict_until(reserve_target))

            if len(self._free_and_pending_pages()) < max(step_pages, reserve_target):
                remaining_waiting.append(req)
                continue

            # Re-fetch after eviction in case reclaim evicted this request's unlocked prefix.
            node = self.prefix_cache.get(req.spec.prefix_group)
            if node is None and not req.prefix_pages and cached_pages > 0:
                uncached_need = req.remaining_prefill_pages
                step_pages = min(self.chunk_pages, max(1, uncached_need))
                if len(self._free_and_pending_pages()) < step_pages + 1:
                    remaining_waiting.append(req)
                    continue

            if req.reserved_prefetch_page is not None:
                self.validator.unfix_load_page(req.reserved_prefetch_page)
                req.reserved_prefetch_page = None

            if req.mamba_slots == 0:
                self.validator.alloc_mamba_slots(req.spec.rid, 1)
                req.mamba_slots = 1

            if node is not None and not req.prefix_pages:
                node.lock_ref += 1
                node.hit_count += 1
                node.last_access_time = float(self.logical_step)
                for p in node.pages:
                    self.validator.inc_lock(p)
                req.prefix_pages = list(node.pages)
                req.locked_from_cache = True
                req.remaining_prefill_pages = max(
                    0, req.remaining_prefill_pages - len(node.pages)
                )

            if step_pages > 0:
                taken = self._take_pages(req.spec.rid, step_pages)
                need_shared = max(
                    0, req.spec.shared_prefix_pages - len(req.prefix_pages)
                )
                to_shared = taken[:need_shared]
                to_priv = taken[need_shared:]
                req.prefix_pages.extend(to_shared)
                req.private_pages.extend(to_priv)
                req.remaining_prefill_pages -= step_pages
                self.processed_tokens += step_pages * self.page_size

            admitted.append(req.spec.rid)
            idx_cur = self.waiting.index(req)
            if req.remaining_prefill_pages > 0:
                self.validator.record_req_progress(req.spec.rid, ReqState.CHUNKING)
                remaining_waiting.insert(0, req)
                # SGLang tracks at most one unfinished chunked request at a time.
                remaining_waiting.extend(self.waiting[idx_cur + 1 :])
                break
            self.validator.record_req_progress(req.spec.rid, ReqState.DECODING)
            self.running.append(req)
            if len(admitted) >= 2:
                remaining_waiting.extend(self.waiting[idx_cur + 1 :])
                break

        self.waiting = remaining_waiting
        return admitted, evicted

    @capacity_decision
    def _step_decode(self) -> Tuple[List[str], List[str], List[int]]:
        retracted: List[str] = []
        evicted: List[int] = []
        if not self.running:
            return [], retracted, evicted

        while self.running:
            needed = len(self.running)
            evicted.extend(self._evict_until(needed))
            if len(self._free_and_pending_pages()) >= needed:
                break
            if len(self.running) == 1:
                last = self.running.pop()
                self._release_req_resources(last, cache_prefix=False)
                self.validator.end_req(last.spec.rid, aborted=True)
                self.completed_rids.add(last.spec.rid)
                return [], retracted, evicted

            order = self.retract_sandbox.order(self.running)  # type: ignore[arg-type]
            victim_idx = order[-1]
            victim = self.running.pop(victim_idx)
            retracted.append(victim.spec.rid)

            saved_mamba = victim.mamba_slots
            if self.hooks.leak_mamba_slot_on_retract:
                victim.mamba_slots = 0
            self._release_req_resources(victim, cache_prefix=False)
            if self.hooks.leak_mamba_slot_on_retract:
                # Orphan the slot in the validator without tracking it on the request.
                victim.mamba_slots = 0
                _ = saved_mamba

            self.validator.record_req_retract(victim.spec.rid)
            victim.remaining_prefill_pages = (
                victim.spec.shared_prefix_pages
                + victim.spec.private_prompt_pages
                + len(victim.output_ids)
            )
            self.waiting.insert(0, victim)
            total_dec = sum(len(r.output_ids) for r in self.running)
            total_max = sum(max(1, r.spec.decode_steps) for r in self.running)
            self.new_token_ratio = self.hooks.post_retract_new_token_ratio_fn(
                total_dec, total_max
            )

        decoded: List[str] = []
        still_running: List[_SimLiveReq] = []
        for req in self.running:
            page = self._take_pages(req.spec.rid, 1)[0]
            req.private_pages.append(page)
            req.output_ids.append(1)
            req.remaining_decode_steps -= 1
            self.validator.record_decode_token_committed(req.spec.rid)
            decoded.append(req.spec.rid)
            if req.remaining_decode_steps <= 0:
                self._release_req_resources(req, cache_prefix=True)
                self.validator.end_req(req.spec.rid, aborted=False)
                self.completed_rids.add(req.spec.rid)
            else:
                still_running.append(req)
        self.running = still_running
        return decoded, retracted, evicted

    def step(self, arriving: Sequence[SimReqSpec]) -> _StepDecision:
        self.logical_step += 1
        # Advance asynchronous device completion according to this rank's lag profile.
        settled = max(0, self.logical_step - 1 - self.settlement_lag)
        self.device_completed_step = max(self.device_completed_step, settled)
        self.validator.settle_pending_through(self.device_completed_step)

        for spec in arriving:
            self.enqueue(spec)

        # Process deterministic client aborts before scheduling the next batch.
        kept_waiting: List[_SimLiveReq] = []
        for req in self.waiting:
            if (
                req.spec.abort_at_step is not None
                and self.logical_step >= req.spec.abort_at_step
            ):
                self._release_req_resources(req, cache_prefix=False)
                self.validator.end_req(req.spec.rid, aborted=True)
                self.completed_rids.add(req.spec.rid)
            else:
                kept_waiting.append(req)
        self.waiting = kept_waiting

        for req in self.waiting:
            if len(req.output_ids) == 0:
                self.wait_steps_by_rid[req.spec.rid] = (
                    self.wait_steps_by_rid.get(req.spec.rid, 0) + 1
                )

        launched = self.validator.record_forward_launch()
        admitted, ev1 = self._admit_waiting()
        decoded, retracted, ev2 = self._step_decode()

        for req in self.running:
            for p in req.prefix_pages + req.private_pages:
                self._page_last_read_step[p] = launched

        if not self.waiting and not self.running:
            # Drain all in-flight device steps at quiescence before idle leak verification.
            self.device_completed_step = launched
            self.validator.settle_pending_through(launched)
            self.validator.check_idle_invariants()

        return _StepDecision(
            admitted_rids=tuple(admitted),
            decoded_rids=tuple(decoded),
            retracted_rids=tuple(retracted),
            evicted_groups=tuple(ev1 + ev2),
        )


def generate_adversarial_workload(
    seed: int = 7, num_requests: int = 28
) -> List[SimReqSpec]:
    """Generate a mixed workload of shared-prefix bursts, cold long prompts, prefetches, and aborts."""
    rng = random.Random(seed)
    specs: List[SimReqSpec] = []
    for i in range(num_requests):
        is_cold = i % 7 == 3
        arrival = i // 2
        if is_cold:
            specs.append(
                SimReqSpec(
                    rid=f"cold_{i}",
                    arrival_step=arrival,
                    prefix_group=1000 + i,
                    shared_prefix_pages=0,
                    private_prompt_pages=4,
                    decode_steps=2,
                    priority=0,
                    needs_host_prefetch=False,
                )
            )
        else:
            abort_step = arrival + 2 if (i % 9 == 5) else None
            specs.append(
                SimReqSpec(
                    rid=f"hot_{i}",
                    arrival_step=arrival,
                    prefix_group=i % 3,
                    shared_prefix_pages=2,
                    private_prompt_pages=rng.randint(1, 2),
                    decode_steps=rng.randint(2, 4),
                    priority=rng.choice([0, 1]),
                    abort_at_step=abort_step,
                    needs_host_prefetch=(i % 4 == 1),
                )
            )
    return specs


def generate_memory_pressure_burst() -> List[SimReqSpec]:
    """Shared-prefix long-decode burst exercising decode OOM retraction and thrash protection."""
    warmup = SimReqSpec(
        rid="prefix_seed",
        arrival_step=0,
        prefix_group=99,
        shared_prefix_pages=4,
        private_prompt_pages=1,
        decode_steps=1,
        priority=0,
    )
    burst = [
        SimReqSpec(
            rid=f"burst_{i}",
            arrival_step=4,
            prefix_group=99,
            shared_prefix_pages=4,
            private_prompt_pages=1,
            decode_steps=15,
            priority=0,
        )
        for i in range(4)
    ]
    return [warmup, *burst]


class SchedulerSimHarness:
    """Runs dual shadow TP/PP ranks under asymmetric stream completion and strict invariants."""

    def __init__(
        self,
        hooks: PolicyHooks = PolicyHooks(),
        *,
        num_pages: int = 18,
        page_size: int = 16,
        mamba_capacity: int = 5,
        chunk_pages: int = 2,
        max_cold_wait_steps: int = 40,
    ) -> None:
        self.hooks = hooks
        self.num_pages = num_pages
        self.page_size = page_size
        self.mamba_capacity = mamba_capacity
        self.chunk_pages = chunk_pages
        self.max_cold_wait_steps = max_cold_wait_steps

    def run_workload(
        self, workload: Sequence[SimReqSpec], *, max_steps: int = 240
    ) -> Dict[str, int]:
        by_step: Dict[int, List[SimReqSpec]] = {}
        for spec in workload:
            by_step.setdefault(spec.arrival_step, []).append(spec)
        last_arrival = max((s.arrival_step for s in workload), default=0)

        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.STRICT):
            rank0 = _SingleRankEngine(
                rank_id=0,
                num_pages=self.num_pages,
                page_size=self.page_size,
                mamba_capacity=self.mamba_capacity,
                chunk_pages=self.chunk_pages,
                settlement_lag=0,
                hooks=self.hooks,
            )
            rank1 = _SingleRankEngine(
                rank_id=1,
                num_pages=self.num_pages,
                page_size=self.page_size,
                mamba_capacity=self.mamba_capacity,
                chunk_pages=self.chunk_pages,
                settlement_lag=2,
                hooks=self.hooks,
            )

            try:
                for step_idx in range(max_steps):
                    arrivals = by_step.get(step_idx, ())
                    d0 = rank0.step(arrivals)
                    d1 = rank1.step(arrivals)
                    if d0 != d1:
                        raise SimulationViolation(
                            "rank_divergence",
                            step_idx + 1,
                            f"rank0={d0} != rank1={d1}",
                        )
                    if (
                        step_idx > last_arrival
                        and not rank0.rid_set_active
                        and not rank1.rid_set_active
                    ):
                        break
                else:
                    raise SimulationViolation(
                        "drain_liveness",
                        max_steps,
                        f"failed to drain {len(workload)} requests within {max_steps} steps",
                    )
            except TraceConformanceError as exc:
                raise SimulationViolation(exc.invariant, exc.step, exc.detail) from exc
            except AssertionError as exc:
                if "observe-only estimate" in str(exc):
                    raise SimulationViolation(
                        "observe_only_violation", rank0.logical_step, str(exc)
                    ) from exc
                raise

        for spec in workload:
            if spec.rid.startswith("cold_") and spec.abort_at_step is None:
                waited = rank0.wait_steps_by_rid.get(spec.rid, 0)
                if waited > self.max_cold_wait_steps:
                    raise SimulationViolation(
                        "starvation",
                        rank0.logical_step,
                        f"{spec.rid} waited {waited} steps > max_cold_wait_steps={self.max_cold_wait_steps}",
                    )

        return dict(rank0.wait_steps_by_rid)


def minimize_workload(
    workload: Sequence[SimReqSpec],
    check_fn: Callable[[Sequence[SimReqSpec]], None],
) -> List[SimReqSpec]:
    """Delta-debugging shrinker reducing a failing request trace to a minimal reproducer."""
    current = list(workload)
    granularity = 2
    while len(current) >= 2:
        chunk_len = max(1, len(current) // granularity)
        reduced = False
        for start in range(0, len(current), chunk_len):
            candidate = current[:start] + current[start + chunk_len :]
            if not candidate:
                continue
            try:
                check_fn(candidate)
            except Exception:
                current = candidate
                granularity = max(2, granularity - 1)
                reduced = True
                break
        if not reduced:
            if granularity >= len(current):
                break
            granularity = min(len(current), granularity * 2)
    return current


def verify_waiting_rank_cpu_complexity(
    propose_fn: Callable[[Tuple[WaitingReqView, ...], int], Sequence[str]],
    *,
    small_n: int = 64,
    large_n: int = 512,
    max_large_ms: float = 25.0,
    max_growth_ratio: float = 28.0,
) -> Tuple[bool, str]:
    """Reject superlinear O(N^2) waiting-queue ranking policies before GPU evaluation."""

    def _views(n: int) -> Tuple[WaitingReqView, ...]:
        return tuple(
            WaitingReqView(
                rid=f"r_{i}",
                input_len=256 + (i % 16) * 64,
                output_len=0,
                matched_prefix_tokens=(i % 8) * 64,
                staged_storage_tokens=0,
                max_new_tokens=128,
                priority=i % 3,
                arrival_processed_tokens=i * 16,
                queue_position=i,
                routing_key=f"k_{i % 4}",
                is_deprioritized=False,
            )
            for i in range(n)
        )

    v_small = _views(small_n)
    v_large = _views(large_n)
    # Warm up once before timing.
    propose_fn(v_small, 10_000)

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        propose_fn(v_small, 10_000)
    small_ms = max(0.02, (time.perf_counter() - t0) * 1000.0 / iters)

    t1 = time.perf_counter()
    for _ in range(iters):
        propose_fn(v_large, 10_000)
    large_ms = (time.perf_counter() - t1) * 1000.0 / iters

    ratio = large_ms / small_ms
    if large_ms > max_large_ms or ratio > max_growth_ratio:
        return (
            False,
            f"O(N^2) CPU regression: T({small_n})={small_ms:.3f}ms, "
            f"T({large_n})={large_ms:.3f}ms, ratio={ratio:.1f}x",
        )
    return (
        True,
        f"T({small_n})={small_ms:.3f}ms, T({large_n})={large_ms:.3f}ms, ratio={ratio:.1f}x",
    )
