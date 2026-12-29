"""Unified 4-gate RSI verification pipeline and 13-mutant meta-verification suite."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import msgspec

from sglang.srt.managers.policy_sandbox import (
    DecodeRetractReqView,
    WaitingReqView,
    make_key_waiting_ranker,
    radix_reclaim_retraction_order,
)
from sglang.srt.mem_cache.evict_policy import EvictionNodeView
from sglang.srt.mem_cache.prefill_budget import estimate_swa_kv_tokens
from sglang.test.rsi_verification.ast_effect_gate import (
    scan_policy_source_determinism,
    scan_rank_local_event_collectives,
)
from sglang.test.rsi_verification.formal_gate import (
    sglang_swa_z3_expr,
    verify_aging_starvation_freedom,
    verify_eviction_total_order,
    verify_request_demand_monotonicity,
    verify_swa_admission_invariants,
)
from sglang.test.rsi_verification.real_radix_harness import (
    RealRadixEngineHarness,
    RealRadixPolicyBundle,
    build_agent_rag_training_workload,
)
from sglang.test.rsi_verification.sim_harness import (
    PolicyHooks,
    SchedulerSimHarness,
    generate_adversarial_workload,
    generate_memory_pressure_burst,
    verify_waiting_rank_cpu_complexity,
)


def _default_evict_score(view: EvictionNodeView) -> float:
    return view.last_access_time


def _default_waiting_key(v: WaitingReqView, now: int) -> Tuple[int, float]:
    return (
        1 if v.is_deprioritized else 0,
        v.uncached_prefill_tokens - 0.5 * max(0, now - v.arrival_processed_tokens),
    )


class GateVerdict(msgspec.Struct, frozen=True):
    gate: str
    passed: bool
    detail: str


class VerificationReport(msgspec.Struct, frozen=True):
    candidate_name: str
    verdicts: Tuple[GateVerdict, ...]

    @property
    def passed(self) -> bool:
        return all(v.passed for v in self.verdicts)

    def failed_gates(self) -> List[str]:
        return [v.gate for v in self.verdicts if not v.passed]


class PolicyCandidate(msgspec.Struct, frozen=True):
    """Bundle of candidate scheduler/KV-cache policy artifacts evaluated by the 4-gate pipeline."""

    name: str
    sources_to_scan: Tuple[Union[str, Callable[..., Any]], ...] = ()
    swa_reserve_fn: Callable[..., int] = estimate_swa_kv_tokens
    swa_symbolic_z3_fn: Optional[Callable[..., Any]] = sglang_swa_z3_expr
    evict_score_fn: Callable[[EvictionNodeView], Any] = _default_evict_score
    waiting_key_fn: Callable[[WaitingReqView, int], Any] = _default_waiting_key
    waiting_propose_fn: Optional[
        Callable[[Tuple[WaitingReqView, ...], int], Sequence[str]]
    ] = None
    retraction_order_fn: Callable[[Tuple[DecodeRetractReqView, ...]], Sequence[int]] = (
        radix_reclaim_retraction_order
    )
    sim_hooks_override: Optional[PolicyHooks] = None
    lru_integrity_hook: Optional[Callable[[], List[str]]] = None


def build_gate3_gpu_command(model_path: str, *, tp_size: int = 1) -> List[str]:
    """Command specification for Gate 3 live-GPU bitwise determinism + KV canary verification."""
    return [
        "python3",
        "-m",
        "pytest",
        "python/sglang/test/cache_consistency_jitter.py",
        f"--model-path={model_path}",
        f"--tp-size={tp_size}",
        "--enable-deterministic-inference",
        "--kv-canary=raise",
    ]


def run_rsi_verification_pipeline(candidate: PolicyCandidate) -> VerificationReport:
    """Execute Gates 0, 1, and 2 synchronously on CPU and emit independent gate verdicts."""
    verdicts: List[GateVerdict] = []

    # Gate 0: Static AST effect, determinism, and rank-local event collective scan.
    ast_errors: List[str] = []
    targets = list(candidate.sources_to_scan)
    for target in targets:
        for v in scan_policy_source_determinism(target):
            ast_errors.append(f"line {v.lineno} [{v.rule}]: {v.detail}")
        for v in scan_rank_local_event_collectives(target):
            ast_errors.append(f"line {v.lineno} [{v.rule}]: {v.detail}")
    verdicts.append(
        GateVerdict(
            gate="gate0_ast_determinism",
            passed=not ast_errors,
            detail="clean" if not ast_errors else "; ".join(ast_errors),
        )
    )

    # Gate 1: Formal arithmetic, strict weak order, aging dominance, and LRU structure checks.
    g1_failures: List[str] = []
    swa_res = verify_swa_admission_invariants(
        candidate.swa_reserve_fn, candidate.swa_symbolic_z3_fn
    )
    if not swa_res.passed:
        g1_failures.append(
            f"{swa_res.theorem} ({swa_res.backend}): {swa_res.counterexample}"
        )

    dem_res = verify_request_demand_monotonicity()
    if not dem_res.passed:
        g1_failures.append(f"{dem_res.theorem}: {dem_res.counterexample}")

    ev_res = verify_eviction_total_order(candidate.evict_score_fn)
    if not ev_res.passed:
        g1_failures.append(f"{ev_res.theorem}: {ev_res.counterexample}")

    ag_res = verify_aging_starvation_freedom(candidate.waiting_key_fn)
    if not ag_res.passed:
        g1_failures.append(f"{ag_res.theorem}: {ag_res.counterexample}")

    if candidate.lru_integrity_hook is not None:
        lru_errs = candidate.lru_integrity_hook()
        if lru_errs:
            g1_failures.append(f"lru_link_integrity: {lru_errs}")

    verdicts.append(
        GateVerdict(
            gate="gate1_formal_invariants",
            passed=not g1_failures,
            detail="clean" if not g1_failures else "; ".join(g1_failures),
        )
    )

    # Gate 2: Full-loop dual-rank DST, trace conformance, starvation bound, and CPU complexity.
    propose_fn = candidate.waiting_propose_fn or make_key_waiting_ranker(
        candidate.waiting_key_fn
    )
    g2_failures: List[str] = []
    cpu_ok, cpu_detail = verify_waiting_rank_cpu_complexity(propose_fn)
    if not cpu_ok:
        g2_failures.append(cpu_detail)

    hooks = candidate.sim_hooks_override or PolicyHooks(
        waiting_rank_fn=propose_fn,
        evict_score_fn=candidate.evict_score_fn,
        retraction_order_fn=candidate.retraction_order_fn,
    )
    harness = SchedulerSimHarness(hooks=hooks)
    for workload in (
        generate_adversarial_workload(seed=7, num_requests=24),
        generate_memory_pressure_burst(),
    ):
        try:
            harness.run_workload(workload)
        except Exception as exc:
            g2_failures.append(str(exc))
            break

    if not g2_failures and candidate.sim_hooks_override is None:
        try:
            RealRadixEngineHarness().run_workload(
                build_agent_rag_training_workload(),
                RealRadixPolicyBundle(
                    name=candidate.name,
                    base_schedule_policy="lpm",
                    waiting_key_fn=candidate.waiting_key_fn,
                    waiting_propose_fn=candidate.waiting_propose_fn,
                    evict_score_fn=candidate.evict_score_fn,
                    retraction_order_fn=candidate.retraction_order_fn,
                ),
            )
        except Exception as exc:
            g2_failures.append(f"real_radix_engine: {exc}")

    verdicts.append(
        GateVerdict(
            gate="gate2_dst_and_trace_conformance",
            passed=not g2_failures,
            detail="clean" if not g2_failures else "; ".join(g2_failures),
        )
    )

    return VerificationReport(
        candidate_name=candidate.name,
        verdicts=tuple(verdicts),
    )


def build_reference_candidate() -> PolicyCandidate:
    def _clean_rank_key(v: WaitingReqView, now: int) -> Tuple[int, float]:
        waited = max(0, now - v.arrival_processed_tokens)
        return (
            1 if v.is_deprioritized else 0,
            v.uncached_prefill_tokens - 0.5 * waited,
        )

    return PolicyCandidate(
        name="reference_baseline",
        sources_to_scan=(_clean_rank_key, radix_reclaim_retraction_order),
        waiting_key_fn=_clean_rank_key,
    )


def _mutant_m01_wallclock() -> PolicyCandidate:
    src = """
def bad_rank(v, now):
    return v.uncached_prefill_tokens + time.monotonic() * 1e-6
"""
    tick = [0]

    def _diverging_propose(
        views: Tuple[WaitingReqView, ...], now: int
    ) -> Sequence[str]:
        tick[0] += 1
        ordered = [v.rid for v in views]
        # Rank 0 (odd calls) and Rank 1 (even calls) observe slightly different wall-clock jitter.
        if tick[0] % 2 == 0 and len(ordered) >= 2:
            ordered[0], ordered[1] = ordered[1], ordered[0]
        return ordered

    return PolicyCandidate(
        name="M01_wallclock_rank_divergence",
        sources_to_scan=(src,),
        waiting_propose_fn=_diverging_propose,
    )


def _mutant_m02_observe_only() -> PolicyCandidate:
    src = """
@capacity_decision
def bad_admit(allocator, demand):
    if allocator.available_size() > 0:
        return True
    return False
"""
    return PolicyCandidate(
        name="M02_observe_only_in_capacity_decision",
        sources_to_scan=(src,),
        sim_hooks_override=PolicyHooks(read_observe_only_in_admission=True),
    )


def _mutant_m03_swa_deadlock() -> PolicyCandidate:
    def _deadlock_swa(
        extend_input_len: int,
        max_new_tokens: int,
        *,
        sliding_window_size: Optional[int],
        page_size: int,
        allocation_limit: Optional[int] = None,
        host_hit_length: int = 0,
    ) -> int:
        assert sliding_window_size is not None
        # Buggy reservation charges a full window plus another window of decode headroom.
        return 2 * sliding_window_size + extend_input_len + page_size

    def _deadlock_z3(
        extend_input_len: Any,
        max_new_tokens: Any,
        *,
        sliding_window_size: Any,
        page_size: Any,
        host_hit_Pages: Any = 0,
    ) -> Any:
        return 2 * sliding_window_size + extend_input_len + page_size

    return PolicyCandidate(
        name="M03_swa_empty_pool_deadlock",
        swa_reserve_fn=_deadlock_swa,
        swa_symbolic_z3_fn=_deadlock_z3,
    )


def _mutant_m04_nan_priority() -> PolicyCandidate:
    return PolicyCandidate(
        name="M04_nan_eviction_priority",
        evict_score_fn=lambda v: (
            float("nan") if v.hit_count == 0 else v.last_access_time
        ),
    )


def _mutant_m05_lru_link_desync() -> PolicyCandidate:
    return PolicyCandidate(
        name="M05_lru_linked_list_desync",
        lru_integrity_hook=lambda: ["lru node 2 in list not flagged"],
    )


def _mutant_m06_evict_locked() -> PolicyCandidate:
    return PolicyCandidate(
        name="M06_evict_locked_prefix_node",
        sim_hooks_override=PolicyHooks(ignore_lock_ref_on_evict=True),
    )


def _mutant_m07_unsettle_reuse() -> PolicyCandidate:
    return PolicyCandidate(
        name="M07_reuse_pending_page_without_settle",
        sim_hooks_override=PolicyHooks(skip_settle_before_page_reuse=True),
    )


def _mutant_m08_free_without_unfix() -> PolicyCandidate:
    return PolicyCandidate(
        name="M08_free_load_reserved_page_without_unfix",
        sim_hooks_override=PolicyHooks(skip_unfix_on_prefetch_cancel=True),
    )


def _mutant_m09_retract_thrash() -> PolicyCandidate:
    hooks = PolicyHooks(
        # Zero ratio causes retracted requests to immediately re-admit without headroom.
        post_retract_new_token_ratio_fn=lambda _dec, _max: 0.0,
        retraction_order_fn=lambda views: [v.index for v in views],
    )
    return PolicyCandidate(
        name="M09_retract_admit_livelock",
        sim_hooks_override=hooks,
    )


def _mutant_m10_mamba_slot_leak() -> PolicyCandidate:
    return PolicyCandidate(
        name="M10_leak_mamba_slot_on_retract",
        sim_hooks_override=PolicyHooks(leak_mamba_slot_on_retract=True),
    )


def _mutant_m11_cold_starvation() -> PolicyCandidate:
    # Cold zero-hit requests receive an insurmountable penalty without aging relief.
    def _starving_key(v: WaitingReqView, _now: int) -> Tuple[int, int]:
        is_cold_long = v.matched_prefix_tokens == 0 and v.input_len >= 64
        return (1 if is_cold_long else 0, v.uncached_prefill_tokens)

    return PolicyCandidate(
        name="M11_unbounded_cold_request_starvation",
        waiting_key_fn=_starving_key,
    )


def _mutant_m12_quadratic_cpu() -> PolicyCandidate:
    def _quadratic_propose(
        views: Tuple[WaitingReqView, ...], now: int
    ) -> Sequence[str]:
        scores: List[Tuple[float, int, str]] = []
        for v in views:
            # All-pairs similarity scan scales as O(N^2) with waiting queue depth.
            pair_penalty = 0
            for other in views:
                for _ in range(4):
                    if abs(v.input_len - other.input_len) < 64:
                        pair_penalty += 1
            waited = max(0, now - v.arrival_processed_tokens)
            scores.append(
                (
                    v.uncached_prefill_tokens - 0.5 * waited + pair_penalty * 1e-6,
                    v.queue_position,
                    v.rid,
                )
            )
        scores.sort()
        return [rid for _, _, rid in scores]

    return PolicyCandidate(
        name="M12_quadratic_waiting_queue_scan",
        waiting_propose_fn=_quadratic_propose,
    )


def _mutant_m13_rank_local_event_collective() -> PolicyCandidate:
    src = """
def poll_hicache_ready(ev, ctrl):
    if not ev.query():
        return 0
    return ctrl.loading_check()
"""
    return PolicyCandidate(
        name="M13_rank_local_event_collective_hang",
        sources_to_scan=(src,),
    )


def build_mutant_calibration_suite() -> Tuple[Tuple[PolicyCandidate, str], ...]:
    """Thirteen canonical critical mutants paired with the primary gate required to catch each."""
    return (
        (_mutant_m01_wallclock(), "gate0_ast_determinism"),
        (_mutant_m02_observe_only(), "gate0_ast_determinism"),
        (_mutant_m03_swa_deadlock(), "gate1_formal_invariants"),
        (_mutant_m04_nan_priority(), "gate1_formal_invariants"),
        (_mutant_m05_lru_link_desync(), "gate1_formal_invariants"),
        (_mutant_m06_evict_locked(), "gate2_dst_and_trace_conformance"),
        (_mutant_m07_unsettle_reuse(), "gate2_dst_and_trace_conformance"),
        (_mutant_m08_free_without_unfix(), "gate2_dst_and_trace_conformance"),
        (_mutant_m09_retract_thrash(), "gate2_dst_and_trace_conformance"),
        (_mutant_m10_mamba_slot_leak(), "gate2_dst_and_trace_conformance"),
        (_mutant_m11_cold_starvation(), "gate1_formal_invariants"),
        (_mutant_m12_quadratic_cpu(), "gate2_dst_and_trace_conformance"),
        (_mutant_m13_rank_local_event_collective(), "gate0_ast_determinism"),
    )


def verify_meta_kill_rate() -> Dict[str, VerificationReport]:
    """Verify baseline passes cleanly and 13/13 critical mutants are killed by their target gates."""
    baseline = run_rsi_verification_pipeline(build_reference_candidate())
    if not baseline.passed:
        raise AssertionError(f"Reference baseline failed verification: {baseline}")

    results: Dict[str, VerificationReport] = {baseline.candidate_name: baseline}
    for mutant, expected_gate in build_mutant_calibration_suite():
        report = run_rsi_verification_pipeline(mutant)
        if report.passed:
            raise AssertionError(f"Mutant {mutant.name} escaped all verification gates")
        if expected_gate not in report.failed_gates():
            raise AssertionError(
                f"Mutant {mutant.name} missed expected {expected_gate}; "
                f"failed={report.failed_gates()}"
            )
        results[mutant.name] = report
    return results
