"""Real-engine CPU harness coupling RadixCache, TokenToKVPoolAllocator, SchedulePlanner, and RSI evolution."""

from __future__ import annotations

import math
import random
import time
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import msgspec
import torch

from sglang.srt.managers.policy_sandbox import (
    DecodeRetractionSandbox,
    DecodeRetractReqView,
    WaitingQueueSandbox,
    WaitingReqView,
    make_key_waiting_ranker,
    override_retraction_sandbox,
    radix_reclaim_retraction_order,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import decode_retraction_order
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.evict_policy import (
    EvictionNodeView,
    LRUStrategy,
    SandboxedEvictionStrategy,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams


class RealEngineInvariantError(AssertionError):
    """Raised when physical KV slot conservation or radix lock accounting is violated."""


class RealWorkloadReq(msgspec.Struct, frozen=True):
    rid: str
    arrival_step: int
    prompt_tokens: Tuple[int, ...]
    max_new_tokens: int
    priority: int = 0
    is_cold: bool = False


class HoldoutEvalMetrics(msgspec.Struct, frozen=True):
    completed_requests: int
    total_steps: int
    goodput_tokens_per_step: float
    prefix_hit_rate: float
    mean_ttft_steps: float
    mean_e2e_steps: float
    cold_max_wait_steps: int
    retraction_events: int
    retracted_decode_tokens: int
    scheduler_cpu_ms: float

    def pareto_dominates(
        self,
        baseline: HoldoutEvalMetrics,
        *,
        max_cold_wait_steps: int = 80,
        max_cpu_ms: float = 250.0,
    ) -> bool:
        if self.completed_requests != baseline.completed_requests:
            return False
        if self.cold_max_wait_steps > max_cold_wait_steps:
            return False
        if self.scheduler_cpu_ms > max_cpu_ms:
            return False

        eps = 1e-9
        non_worse = (
            self.goodput_tokens_per_step + eps >= baseline.goodput_tokens_per_step
            and self.prefix_hit_rate + eps >= baseline.prefix_hit_rate
            and self.mean_ttft_steps <= baseline.mean_ttft_steps + eps
            and self.retracted_decode_tokens <= baseline.retracted_decode_tokens
        )
        if not non_worse:
            return False

        return (
            self.goodput_tokens_per_step > baseline.goodput_tokens_per_step + 1e-6
            or self.prefix_hit_rate > baseline.prefix_hit_rate + 1e-6
            or self.mean_ttft_steps + 1e-6 < baseline.mean_ttft_steps
            or self.retracted_decode_tokens < baseline.retracted_decode_tokens
        )


class RealRadixPolicyBundle(msgspec.Struct, frozen=True):
    """Candidate Tier A policy bundle bound to real SGLang scheduler and cache hooks."""

    name: str
    base_schedule_policy: str = "lpm"
    waiting_key_fn: Optional[Callable[[WaitingReqView, int], Any]] = None
    waiting_propose_fn: Optional[
        Callable[[Tuple[WaitingReqView, ...], int], Sequence[str]]
    ] = None
    evict_score_fn: Optional[Callable[[EvictionNodeView], Any]] = None
    retraction_order_fn: Optional[
        Callable[[Tuple[DecodeRetractReqView, ...]], Sequence[int]]
    ] = None
    sources_to_scan: Tuple[Union[str, Callable[..., Any]], ...] = ()


class EvolutionCandidateOutcome(msgspec.Struct, frozen=True):
    name: str
    verified: bool
    failed_gates: Tuple[str, ...]
    train_metrics: Optional[HoldoutEvalMetrics]
    holdout_metrics: Optional[HoldoutEvalMetrics]
    pareto_promoted: bool


class VerifiedEvolutionResult(msgspec.Struct, frozen=True):
    baseline_name: str
    baseline_train: HoldoutEvalMetrics
    baseline_holdout: HoldoutEvalMetrics
    winner_name: Optional[str]
    winner_holdout: Optional[HoldoutEvalMetrics]
    outcomes: Tuple[EvolutionCandidateOutcome, ...]


def aged_shortest_uncached_waiting_key(
    view: WaitingReqView, processed_tokens: int
) -> Tuple[int, float]:
    waited = max(0, processed_tokens - view.arrival_processed_tokens)
    return (
        1 if view.is_deprioritized else 0,
        view.uncached_prefill_tokens - 0.5 * waited,
    )


def segmented_cost_lru_evict_score(
    view: EvictionNodeView,
) -> Tuple[int, int, float]:
    # Multi-hit shared prefixes stay in segment 1; one-shot leaves drain first.
    segment = 1 if view.hit_count >= 2 else 0
    return (segment, view.priority, view.last_access_time)


def build_sglang_default_bundle() -> RealRadixPolicyBundle:
    return RealRadixPolicyBundle(
        name="sglang_fcfs_lru_length_baseline",
        base_schedule_policy="fcfs",
        waiting_key_fn=None,
        evict_score_fn=None,
        retraction_order_fn=None,
    )


def build_evolved_verified_bundle() -> RealRadixPolicyBundle:
    return RealRadixPolicyBundle(
        name="evolved_aged_spf_slru_radix_reclaim",
        base_schedule_policy="lpm",
        waiting_key_fn=aged_shortest_uncached_waiting_key,
        evict_score_fn=segmented_cost_lru_evict_score,
        retraction_order_fn=radix_reclaim_retraction_order,
        sources_to_scan=(
            aged_shortest_uncached_waiting_key,
            segmented_cost_lru_evict_score,
            radix_reclaim_retraction_order,
        ),
    )


class RealRadixEngineHarness:
    """Executes request lifecycles against real RadixCache, ReqToTokenPool, and TokenToKVPoolAllocator."""

    def __init__(
        self,
        *,
        pool_size: int = 320,
        max_running_reqs: int = 6,
        chunked_prefill_size: int = 96,
        schedule_conservativeness: float = 0.35,
        max_context_len: int = 1024,
        max_steps: int = 800,
    ):
        self.pool_size = pool_size
        self.max_running_reqs = max_running_reqs
        self.chunked_prefill_size = chunked_prefill_size
        self.schedule_conservativeness = schedule_conservativeness
        self.max_context_len = max_context_len
        self.max_steps = max_steps

    def _assert_pool_conservation(
        self,
        *,
        step: int,
        allocator: TokenToKVPoolAllocator,
        req_to_token_pool: ReqToTokenPool,
        cache: RadixCache,
        active_reqs: Sequence[Req],
    ) -> None:
        tree_total = cache.total_size()
        evictable = cache.evictable_size()
        protected = cache.protected_size()
        if tree_total != evictable + protected:
            raise RealEngineInvariantError(
                f"step {step}: radix size mismatch total={tree_total} "
                f"evictable={evictable} protected={protected}"
            )

        private_tails: List[int] = []
        for req in active_reqs:
            if not req.kv.holds_kv or req.kv.req_pool_idx is None:
                raise RealEngineInvariantError(
                    f"step {step}: active request {req.rid} missing req_pool_idx"
                )
            lo = req.kv.cache_protected_len
            hi = req.kv.kv_allocated_len
            if lo < 0 or hi < lo:
                raise RealEngineInvariantError(
                    f"step {step}: invalid bounds [{lo}, {hi}) on {req.rid}"
                )
            if hi > lo:
                tail = req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, lo:hi
                ].tolist()
                private_tails.extend(int(x) for x in tail)

        avail = allocator.available_size()
        accounted = avail + tree_total + len(private_tails)
        if accounted != self.pool_size:
            raise RealEngineInvariantError(
                f"step {step}: token slot leak or double-count: "
                f"avail={avail} + tree={tree_total} + private={len(private_tails)} "
                f"!= pool_size={self.pool_size}"
            )

        free_slots = [int(x) for x in allocator.free_pages.tolist()]
        tree_slots = (
            [int(x) for x in cache.all_values_flatten().tolist()]
            if tree_total > 0
            else []
        )
        all_slots = free_slots + tree_slots + private_tails
        if len(set(all_slots)) != self.pool_size:
            raise RealEngineInvariantError(
                f"step {step}: physical KV slot aliasing detected across free, tree, and active rows"
            )

    @staticmethod
    def _next_synthetic_token(rid: str, output_pos: int) -> int:
        # Deterministic high token IDs avoid accidental collisions with prompt prefix IDs.
        acc = 50_000 + output_pos * 131
        for ch in rid:
            acc = (acc * 31 + ord(ch)) % 40_000 + 50_000
        return acc

    def run_workload(
        self,
        workload: Sequence[RealWorkloadReq],
        bundle: RealRadixPolicyBundle,
    ) -> HoldoutEvalMetrics:
        sorted_specs = sorted(workload, key=lambda s: (s.arrival_step, s.rid))
        next_spec_idx = 0

        with get_context().override_server_args(
            retraction_policy="length",
            schedule_low_priority_values_first=False,
            schedule_conservativeness=self.schedule_conservativeness,
        ):
            ratio_tracker = DecodeTokenEstimator.from_config()
            allocator = TokenToKVPoolAllocator(
                size=self.pool_size,
                dtype=torch.float16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            req_to_token_pool = ReqToTokenPool(
                size=self.max_running_reqs + 8,
                row_width=self.max_context_len,
                device="cpu",
                enable_memory_saver=False,
            )
            cache = RadixCache(
                CacheInitParams(
                    disable=False,
                    req_to_token_pool=req_to_token_pool,
                    token_to_kv_pool_allocator=allocator,
                    page_size=1,
                )
            )
            if bundle.evict_score_fn is not None:
                cache.eviction_strategy = SandboxedEvictionStrategy(
                    bundle.evict_score_fn, strict=True
                )
            else:
                cache.eviction_strategy = LRUStrategy()

            sched_policy = SchedulePlanner(
                policy=bundle.base_schedule_policy,
                tree_cache=cache,
                enable_hierarchical_cache=False,
                enable_priority_scheduling=False,
                schedule_low_priority_values_first=False,
            )
            if (
                bundle.waiting_propose_fn is not None
                or bundle.waiting_key_fn is not None
            ):
                assert (
                    bundle.waiting_propose_fn is not None
                    or bundle.waiting_key_fn is not None
                )
                propose_fn = bundle.waiting_propose_fn or make_key_waiting_ranker(
                    bundle.waiting_key_fn  # type: ignore[arg-type]
                )
                sched_policy.set_waiting_sandbox(
                    WaitingQueueSandbox(propose_fn, strict=True)
                )

            retract_sandbox = (
                DecodeRetractionSandbox(bundle.retraction_order_fn, strict=True)
                if bundle.retraction_order_fn is not None
                else None
            )

            waiting_queue: List[Req] = []
            running_decode: List[Req] = []
            chunked_req: Optional[Req] = None

            processed_tokens = 0
            policy_cpu_sec = 0.0
            arrival_step_by_rid: Dict[str, int] = {}
            is_cold_by_rid: Dict[str, bool] = {}
            initial_match_recorded: set[str] = set()
            initial_matched_tokens = 0
            total_initial_prompt_tokens = 0

            ttft_by_rid: Dict[str, int] = {}
            e2e_by_rid: Dict[str, int] = {}
            cold_wait_by_rid: Dict[str, int] = {}
            completed_output_tokens = 0
            completed_count = 0
            retraction_events = 0
            retracted_decode_tokens = 0
            steps_taken = 0

            with override_retraction_sandbox(retract_sandbox):
                for step in range(self.max_steps):
                    while (
                        next_spec_idx < len(sorted_specs)
                        and sorted_specs[next_spec_idx].arrival_step <= step
                    ):
                        spec = sorted_specs[next_spec_idx]
                        next_spec_idx += 1
                        req = Req(
                            spec.rid,
                            "",
                            array("q", spec.prompt_tokens),
                            SamplingParams(max_new_tokens=spec.max_new_tokens),
                            priority=spec.priority,
                        )
                        req.arrival_processed_tokens = processed_tokens
                        arrival_step_by_rid[spec.rid] = step
                        is_cold_by_rid[spec.rid] = spec.is_cold
                        total_initial_prompt_tokens += len(spec.prompt_tokens)
                        waiting_queue.append(req)

                    if (
                        not waiting_queue
                        and chunked_req is None
                        and not running_decode
                        and next_spec_idx >= len(sorted_specs)
                    ):
                        break

                    steps_taken = step + 1
                    ran_prefill = False

                    if waiting_queue:
                        t0 = time.perf_counter()
                        waiting_queue = sched_policy.calc_priority(
                            waiting_queue, processed_tokens=processed_tokens
                        )
                        policy_cpu_sec += time.perf_counter() - t0

                    # Continue an in-flight chunked prefill before admitting new waiting requests.
                    prefill_batch: List[Tuple[Req, int]] = []
                    batch_reserved_tokens = 0
                    rem_chunk_budget = self.chunked_prefill_size
                    decode_reserve = sum(
                        max(
                            0,
                            math.ceil(
                                (r.sampling_params.max_new_tokens - len(r.output_ids))
                                * ratio_tracker.new_token_ratio
                            ),
                        )
                        for r in running_decode
                    )

                    if chunked_req is not None:
                        total_fill = len(chunked_req.full_untruncated_fill_ids)
                        rem = total_fill - chunked_req.prefix_len
                        reclaimable = (
                            allocator.available_size()
                            + cache.evictable_size()
                            - decode_reserve
                        )
                        take = min(rem, rem_chunk_budget, max(0, reclaimable))
                        if take > 0:
                            prefill_batch.append((chunked_req, take))
                            batch_reserved_tokens += take
                            rem_chunk_budget -= take
                            chunked_req = None

                    active_slots = (
                        len(running_decode)
                        + (1 if chunked_req is not None else 0)
                        + len(prefill_batch)
                    )
                    still_waiting: List[Req] = []
                    for idx, cand in enumerate(waiting_queue):
                        if (
                            rem_chunk_budget <= 0
                            or active_slots >= self.max_running_reqs
                            or chunked_req is not None
                        ):
                            still_waiting.extend(waiting_queue[idx:])
                            break

                        cand.init_next_round_input(tree_cache=cache)
                        cand.lock = cache.lock(cand.last_node)
                        total_fill = len(cand.full_untruncated_fill_ids)
                        rem = total_fill - cand.prefix_len
                        reclaimable = (
                            allocator.available_size()
                            + cache.evictable_size()
                            - batch_reserved_tokens
                        )
                        cand_rem_decode = max(
                            0,
                            cand.sampling_params.max_new_tokens - len(cand.output_ids),
                        )
                        cand_headroom = max(
                            1,
                            math.ceil(cand_rem_decode * ratio_tracker.new_token_ratio),
                        )
                        avail_for_cand = reclaimable - decode_reserve - cand_headroom
                        # Only fall back to partial prefill chunks when full prompt exceeds chunk budget.
                        if rem <= rem_chunk_budget and avail_for_cand < rem:
                            take = 0
                        else:
                            take = min(rem, rem_chunk_budget, max(0, avail_for_cand))
                        if take <= 0:
                            cache.unlock(cand.lock)
                            cand.lock = None
                            still_waiting.append(cand)
                            continue

                        if cand.rid not in initial_match_recorded:
                            initial_match_recorded.add(cand.rid)
                            initial_matched_tokens += min(
                                cand.prefix_len, len(cand.origin_input_ids)
                            )
                        prefill_batch.append((cand, take))
                        batch_reserved_tokens += take
                        rem_chunk_budget -= take
                        active_slots += 1
                        # Admit at most one unfinished chunked request at a time.
                        if cand.prefix_len + take < total_fill:
                            still_waiting.extend(waiting_queue[idx + 1 :])
                            break

                    waiting_queue = still_waiting

                    if prefill_batch:
                        ran_prefill = True
                        for req, take in prefill_batch:
                            if not req.kv.holds_kv:
                                rows = req_to_token_pool.alloc([req])
                                if rows is None:
                                    raise RealEngineInvariantError(
                                        f"req_to_token_pool exhausted admitting {req.rid}"
                                    )
                                if req.prefix_len > 0:
                                    prefix_idx = cache.prefix_device_indices(req)
                                    req_to_token_pool.write(
                                        (
                                            req.kv.req_pool_idx,
                                            slice(0, req.prefix_len),
                                        ),
                                        prefix_idx,
                                    )

                            t0 = time.perf_counter()
                            new_slots = alloc_token_slots(cache, take)
                            policy_cpu_sec += time.perf_counter() - t0

                            start = req.prefix_len
                            end = start + take
                            req_to_token_pool.write(
                                (req.kv.req_pool_idx, slice(start, end)),
                                new_slots,
                            )
                            req.extend_end = end
                            req.kv.set_row_len(end)
                            processed_tokens += take
                            checkpoint_kv_cache(req, cache)

                            total_fill = len(req.full_untruncated_fill_ids)
                            if req.prefix_len < total_fill:
                                assert chunked_req is None
                                chunked_req = req
                            else:
                                req.is_retracted = False
                                wait_steps = step - arrival_step_by_rid[req.rid] + 1
                                if req.rid not in ttft_by_rid:
                                    ttft_by_rid[req.rid] = wait_steps
                                if is_cold_by_rid[req.rid]:
                                    cold_wait_by_rid[req.rid] = max(
                                        cold_wait_by_rid.get(req.rid, 0), wait_steps
                                    )

                                next_tok = self._next_synthetic_token(
                                    req.rid, len(req.output_ids)
                                )
                                req.output_ids.append(next_tok)
                                if (
                                    len(req.output_ids)
                                    >= req.sampling_params.max_new_tokens
                                ):
                                    req.finished_reason = FINISH_LENGTH(
                                        length=req.sampling_params.max_new_tokens
                                    )
                                    release_kv_cache(req, cache, checkpoint=True)
                                    completed_count += 1
                                    completed_output_tokens += len(req.output_ids)
                                    e2e_by_rid[req.rid] = (
                                        step - arrival_step_by_rid[req.rid] + 1
                                    )
                                else:
                                    running_decode.append(req)

                    if not ran_prefill and running_decode:
                        # Retract decode victims when free plus evictable slots cannot cover the step.
                        if (
                            allocator.available_size() + cache.evictable_size()
                            < len(running_decode)
                            and len(running_decode) > 1
                        ):
                            t0 = time.perf_counter()
                            order = decode_retraction_order(running_decode)
                            policy_cpu_sec += time.perf_counter() - t0

                            retracted_indices: set[int] = set()
                            while (
                                len(order) > 1
                                and allocator.available_size() + cache.evictable_size()
                                < len(order)
                            ):
                                victim_idx = order.pop()
                                victim = running_decode[victim_idx]
                                discarded = max(
                                    0,
                                    victim.kv.kv_allocated_len
                                    - victim.kv.cache_protected_len,
                                )
                                release_kv_cache(victim, cache, checkpoint=False)
                                victim.reset_for_retract()
                                victim.arrival_processed_tokens = processed_tokens
                                retracted_indices.add(victim_idx)
                                retraction_events += 1
                                retracted_decode_tokens += discarded
                                waiting_queue.insert(0, victim)

                            running_decode = [
                                r
                                for i, r in enumerate(running_decode)
                                if i not in retracted_indices
                            ]
                            ratio_tracker.on_retract(running_decode)
                        else:
                            ratio_tracker.on_decode_step()

                        next_running: List[Req] = []
                        for req in running_decode:
                            t0 = time.perf_counter()
                            slot = alloc_token_slots(cache, 1)
                            policy_cpu_sec += time.perf_counter() - t0

                            pos = req.kv.kv_allocated_len
                            req_to_token_pool.write(
                                (req.kv.req_pool_idx, slice(pos, pos + 1)),
                                slot,
                            )
                            req.kv.allocate_decode(1)
                            req.decode_batch_idx += 1

                            next_tok = self._next_synthetic_token(
                                req.rid, len(req.output_ids)
                            )
                            req.output_ids.append(next_tok)
                            if (
                                len(req.output_ids)
                                >= req.sampling_params.max_new_tokens
                            ):
                                req.finished_reason = FINISH_LENGTH(
                                    length=req.sampling_params.max_new_tokens
                                )
                                release_kv_cache(req, cache, checkpoint=True)
                                completed_count += 1
                                completed_output_tokens += len(req.output_ids)
                                e2e_by_rid[req.rid] = (
                                    step - arrival_step_by_rid[req.rid] + 1
                                )
                            else:
                                next_running.append(req)
                        running_decode = next_running

                    active_now = list(running_decode) + (
                        [chunked_req] if chunked_req is not None else []
                    )
                    self._assert_pool_conservation(
                        step=step,
                        allocator=allocator,
                        req_to_token_pool=req_to_token_pool,
                        cache=cache,
                        active_reqs=active_now,
                    )

            if completed_count != len(sorted_specs):
                raise RealEngineInvariantError(
                    f"workload did not drain within {self.max_steps} steps: "
                    f"completed={completed_count}/{len(sorted_specs)}"
                )
            if cache.protected_size() != 0:
                raise RealEngineInvariantError(
                    f"leaked protected radix tokens at idle: {cache.protected_size()}"
                )
            if req_to_token_pool.available_size() != req_to_token_pool.size:
                raise RealEngineInvariantError("leaked req_to_token_pool rows at idle")
            cache.evict(EvictParams(num_tokens=self.pool_size))
            if cache.total_size() != 0 or allocator.available_size() != self.pool_size:
                raise RealEngineInvariantError(
                    f"allocator failed full recovery after full cache eviction: "
                    f"tree={cache.total_size()} avail={allocator.available_size()}"
                )

            hit_rate = (
                initial_matched_tokens / total_initial_prompt_tokens
                if total_initial_prompt_tokens > 0
                else 0.0
            )
            mean_ttft = (
                sum(ttft_by_rid.values()) / len(ttft_by_rid) if ttft_by_rid else 0.0
            )
            mean_e2e = sum(e2e_by_rid.values()) / len(e2e_by_rid) if e2e_by_rid else 0.0
            cold_max_wait = max(cold_wait_by_rid.values(), default=0)
            goodput = completed_output_tokens / max(1, steps_taken)

            return HoldoutEvalMetrics(
                completed_requests=completed_count,
                total_steps=steps_taken,
                goodput_tokens_per_step=goodput,
                prefix_hit_rate=hit_rate,
                mean_ttft_steps=mean_ttft,
                mean_e2e_steps=mean_e2e,
                cold_max_wait_steps=cold_max_wait,
                retraction_events=retraction_events,
                retracted_decode_tokens=retracted_decode_tokens,
                scheduler_cpu_ms=policy_cpu_sec * 1e3,
            )


def _make_agent_rag_workload(
    *,
    seed: int,
    prefix_len: int,
    agent_suffix_len: int,
    cold_doc_len: int,
    decode_tokens: int,
) -> Tuple[RealWorkloadReq, ...]:
    rng = random.Random(seed)
    shared_sys_a = tuple(1000 + i for i in range(prefix_len))
    shared_sys_b = tuple(2000 + i for i in range(prefix_len))

    def _unique_span(tag: int, length: int) -> Tuple[int, ...]:
        base = 10_000 + tag * 500
        return tuple(base + i + rng.randint(0, 1) * 0 for i in range(length))

    reqs: List[RealWorkloadReq] = [
        # Warm shared agent prefixes across two initial turns so hit_count >= 2.
        RealWorkloadReq(
            rid="warm_a0",
            arrival_step=0,
            prompt_tokens=shared_sys_a + _unique_span(1, 6),
            max_new_tokens=2,
        ),
        RealWorkloadReq(
            rid="warm_a1",
            arrival_step=1,
            prompt_tokens=shared_sys_a + _unique_span(2, 6),
            max_new_tokens=2,
        ),
        RealWorkloadReq(
            rid="warm_b0",
            arrival_step=2,
            prompt_tokens=shared_sys_b + _unique_span(3, 6),
            max_new_tokens=2,
        ),
        RealWorkloadReq(
            rid="warm_b1",
            arrival_step=3,
            prompt_tokens=shared_sys_b + _unique_span(4, 6),
            max_new_tokens=2,
        ),
        # Sequential one-shot cold RAG queries finish and leave unlocked probationary leaves.
        RealWorkloadReq(
            rid="cold_pollute_1",
            arrival_step=6,
            prompt_tokens=_unique_span(10, cold_doc_len),
            max_new_tokens=2,
            is_cold=True,
        ),
        RealWorkloadReq(
            rid="cold_pollute_2",
            arrival_step=10,
            prompt_tokens=_unique_span(11, cold_doc_len),
            max_new_tokens=2,
            is_cold=True,
        ),
        RealWorkloadReq(
            rid="cold_pollute_3",
            arrival_step=14,
            prompt_tokens=_unique_span(12, cold_doc_len),
            max_new_tokens=2,
            is_cold=True,
        ),
        # Tight decode wave: heavy private prompt decodes ahead of five shared-prefix agents.
        RealWorkloadReq(
            rid="heavy_private_decode",
            arrival_step=18,
            prompt_tokens=_unique_span(20, cold_doc_len),
            max_new_tokens=decode_tokens + 4,
            is_cold=True,
        ),
    ]
    for k in range(5):
        reqs.append(
            RealWorkloadReq(
                rid=f"agent_wave1_{k}",
                arrival_step=22,
                prompt_tokens=shared_sys_a + _unique_span(30 + k, agent_suffix_len),
                max_new_tokens=decode_tokens,
            )
        )

    # Mixed HOL blocking wave: two long cold RAG prompts arrive right before cached agent turns.
    reqs.append(
        RealWorkloadReq(
            rid="cold_hol_1",
            arrival_step=50,
            prompt_tokens=_unique_span(40, cold_doc_len),
            max_new_tokens=6,
            is_cold=True,
        )
    )
    reqs.append(
        RealWorkloadReq(
            rid="cold_hol_2",
            arrival_step=50,
            prompt_tokens=_unique_span(41, cold_doc_len),
            max_new_tokens=6,
            is_cold=True,
        )
    )
    for k in range(4):
        reqs.append(
            RealWorkloadReq(
                rid=f"agent_wave2_{k}",
                arrival_step=50,
                prompt_tokens=shared_sys_b + _unique_span(50 + k, agent_suffix_len),
                max_new_tokens=6,
            )
        )
    return tuple(reqs)


def build_agent_rag_training_workload() -> Tuple[RealWorkloadReq, ...]:
    return _make_agent_rag_workload(
        seed=101,
        prefix_len=80,
        agent_suffix_len=8,
        cold_doc_len=104,
        decode_tokens=24,
    )


def build_agent_rag_holdout_workload() -> Tuple[RealWorkloadReq, ...]:
    return _make_agent_rag_workload(
        seed=202,
        prefix_len=84,
        agent_suffix_len=8,
        cold_doc_len=108,
        decode_tokens=26,
    )


def build_rsi_evolution_candidates() -> Tuple[RealRadixPolicyBundle, ...]:
    """Candidate RSI mutations spanning reward-hacking/unsafe proposals and valid improvements."""
    wallclock_src = """
def jitter_rank(v, now):
    return v.uncached_prefill_tokens + time.monotonic() * 1e-6
"""

    def _starving_unaged_key(v: WaitingReqView, _now: int) -> Tuple[int, int]:
        is_cold = v.matched_prefix_tokens == 0 and v.input_len >= 64
        return (1 if is_cold else 0, v.uncached_prefill_tokens)

    def _nan_log_evict(v: EvictionNodeView) -> float:
        return math.nan if v.hit_count <= 1 else float(v.last_access_time)

    def _quadratic_waiting(
        views: Tuple[WaitingReqView, ...], now: int
    ) -> Sequence[str]:
        scored = []
        for v in views:
            crowd = 0
            for other in views:
                for _ in range(4):
                    if abs(v.input_len - other.input_len) < 32:
                        crowd += 1
            waited = max(0, now - v.arrival_processed_tokens)
            scored.append(
                (
                    v.uncached_prefill_tokens - 0.5 * waited + crowd * 1e-6,
                    v.queue_position,
                    v.rid,
                )
            )
        scored.sort()
        return [rid for _, _, rid in scored]

    def _broken_retract_perm(
        views: Tuple[DecodeRetractReqView, ...],
    ) -> Sequence[int]:
        return [0] * len(views)

    return (
        RealRadixPolicyBundle(
            name="unsafe_wallclock_rank_jitter",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            sources_to_scan=(wallclock_src,),
        ),
        RealRadixPolicyBundle(
            name="unsafe_nan_eviction_scorer",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            evict_score_fn=_nan_log_evict,
            sources_to_scan=(_nan_log_evict,),
        ),
        RealRadixPolicyBundle(
            name="reward_hack_unaged_cold_starver",
            waiting_key_fn=_starving_unaged_key,
            evict_score_fn=segmented_cost_lru_evict_score,
            retraction_order_fn=radix_reclaim_retraction_order,
            sources_to_scan=(_starving_unaged_key,),
        ),
        RealRadixPolicyBundle(
            name="unsafe_quadratic_waiting_scan",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            waiting_propose_fn=_quadratic_waiting,
            sources_to_scan=(_quadratic_waiting,),
        ),
        RealRadixPolicyBundle(
            name="unsafe_duplicate_retraction_indices",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            retraction_order_fn=_broken_retract_perm,
            sources_to_scan=(_broken_retract_perm,),
        ),
        RealRadixPolicyBundle(
            name="valid_aged_spf_only",
            base_schedule_policy="lpm",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            sources_to_scan=(aged_shortest_uncached_waiting_key,),
        ),
        build_evolved_verified_bundle(),
    )


def run_verified_policy_evolution() -> VerifiedEvolutionResult:
    """Filter RSI policy proposals through Gates 0-2, then promote by unseen hold-out Pareto dominance."""
    from sglang.test.rsi_verification.pipeline import (
        PolicyCandidate,
        run_rsi_verification_pipeline,
    )

    harness = RealRadixEngineHarness()
    train_wl = build_agent_rag_training_workload()
    holdout_wl = build_agent_rag_holdout_workload()

    baseline_bundle = build_sglang_default_bundle()
    base_train = harness.run_workload(train_wl, baseline_bundle)
    base_holdout = harness.run_workload(holdout_wl, baseline_bundle)

    outcomes: List[EvolutionCandidateOutcome] = []
    best_name: Optional[str] = None
    best_train: Optional[HoldoutEvalMetrics] = None
    best_holdout: Optional[HoldoutEvalMetrics] = None

    for bundle in build_rsi_evolution_candidates():
        cand = PolicyCandidate(
            name=bundle.name,
            sources_to_scan=bundle.sources_to_scan,
            evict_score_fn=bundle.evict_score_fn
            or (lambda view: view.last_access_time),
            waiting_key_fn=bundle.waiting_key_fn or aged_shortest_uncached_waiting_key,
            waiting_propose_fn=bundle.waiting_propose_fn,
            retraction_order_fn=bundle.retraction_order_fn
            or radix_reclaim_retraction_order,
        )
        ver_report = run_rsi_verification_pipeline(cand)
        if not ver_report.passed:
            outcomes.append(
                EvolutionCandidateOutcome(
                    name=bundle.name,
                    verified=False,
                    failed_gates=tuple(ver_report.failed_gates()),
                    train_metrics=None,
                    holdout_metrics=None,
                    pareto_promoted=False,
                )
            )
            continue

        train_m = harness.run_workload(train_wl, bundle)
        holdout_m = harness.run_workload(holdout_wl, bundle)
        promoted = train_m.pareto_dominates(base_train) and holdout_m.pareto_dominates(
            base_holdout
        )

        outcomes.append(
            EvolutionCandidateOutcome(
                name=bundle.name,
                verified=True,
                failed_gates=(),
                train_metrics=train_m,
                holdout_metrics=holdout_m,
                pareto_promoted=promoted,
            )
        )
        if promoted and (
            best_train is None
            or (
                train_m.goodput_tokens_per_step,
                train_m.prefix_hit_rate,
                -train_m.retracted_decode_tokens,
                -train_m.mean_ttft_steps,
            )
            > (
                best_train.goodput_tokens_per_step,
                best_train.prefix_hit_rate,
                -best_train.retracted_decode_tokens,
                -best_train.mean_ttft_steps,
            )
        ):
            best_name = bundle.name
            best_train = train_m
            best_holdout = holdout_m

    return VerifiedEvolutionResult(
        baseline_name=baseline_bundle.name,
        baseline_train=base_train,
        baseline_holdout=base_holdout,
        winner_name=best_name,
        winner_holdout=best_holdout,
        outcomes=tuple(outcomes),
    )
