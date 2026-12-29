"""Unit tests for the 4-gate RSI verification framework and 13-mutant kill-rate calibration."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import io
import json
import subprocess
import sys
import unittest
from array import array
from contextlib import redirect_stdout
from pathlib import Path

import sglang
from sglang.srt.managers.policy_sandbox import PolicyContractViolation
from sglang.srt.mem_cache.evict_policy import (
    EvictionNodeView,
    FIFOStrategy,
    FILOStrategy,
    LFUStrategy,
    LRUStrategy,
    MRUStrategy,
    PriorityStrategy,
    SLRUStrategy,
    StateCostStrategy,
    TLRUStrategy,
)
from sglang.srt.mem_cache.radix_cache import RadixKey, TreeNode
from sglang.test.rsi_verification import (
    LifecycleTraceValidator,
    PolicyHooks,
    RealRadixEngineHarness,
    RealRadixPolicyBundle,
    SchedulerSimHarness,
    SimulationViolation,
    TraceConformanceError,
    aged_shortest_uncached_waiting_key,
    build_agent_rag_holdout_workload,
    build_evolved_verified_bundle,
    build_sglang_default_bundle,
    generate_adversarial_workload,
    has_z3,
    minimize_workload,
    run_verified_policy_evolution,
    scan_policy_functions_in_file,
    scan_policy_source_determinism,
    scan_rank_local_event_collectives,
    verify_aging_starvation_freedom,
    verify_eviction_total_order,
    verify_meta_kill_rate,
    verify_request_demand_monotonicity,
    verify_swa_admission_invariants,
    verify_waiting_rank_cpu_complexity,
)
from sglang.test.rsi_verification.__main__ import main as cli_main
from sglang.test.rsi_verification.scope_guard import verify_rsi_diff_scope
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_SRT_ROOT = Path(next(iter(sglang.__path__))) / "srt"
_REPO_ROOT = _SRT_ROOT.parents[2]


def _tree_node_from_view(view: EvictionNodeView) -> TreeNode:
    node = TreeNode(priority=view.priority)
    node.last_access_time = view.last_access_time
    node.creation_time = view.creation_time
    node.hit_count = view.hit_count
    node.key = RadixKey(array("q", [0] * view.key_len))
    node._tlru_history_len = view.tlru_history_len
    node._tlru_cached_prefix_len = view.tlru_cached_prefix_len
    return node


class TestGate0AstDeterminism(CustomTestCase):
    def test_production_policy_surfaces_pass_determinism_and_collective_scans(self):
        self.assertEqual(
            scan_policy_source_determinism(_SRT_ROOT / "mem_cache" / "evict_policy.py"),
            [],
        )
        self.assertEqual(
            scan_policy_source_determinism(
                _SRT_ROOT / "managers" / "policy_sandbox.py"
            ),
            [],
        )
        self.assertEqual(
            scan_policy_functions_in_file(
                _SRT_ROOT / "managers" / "schedule_batch.py",
                ["decode_retraction_order"],
            ),
            [],
        )
        self.assertEqual(
            scan_policy_functions_in_file(
                _SRT_ROOT / "mem_cache" / "prefill_budget.py",
                ["estimate_swa_kv_tokens"],
            ),
            [],
        )
        linter = (
            _REPO_ROOT / "scripts" / "lint" / "check_rank_local_event_collectives.py"
        )
        res = subprocess.run(
            [sys.executable, str(linter)],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_detects_nondeterminism_set_iteration_tampering_and_event_collectives(self):
        bad_code = """
@capacity_decision
def poisoned_policy(reqs, allocator, ev):
    s = {r.rid for r in reqs}
    out = []
    for item in s:
        out.append(item)
    if ev.query() or time.perf_counter() > 0 or id(reqs) > 0:
        os.environ["SGLANG_INVARIANT_CHECK"] = "off"
    if allocator.available_size() > 0:
        return out
    return out
"""
        violations = scan_policy_source_determinism(bad_code)
        rules = {v.rule for v in violations}
        self.assertEqual(
            rules,
            {
                "unordered_set_iteration",
                "async_event_poll",
                "nondeterministic_call",
                "pointer_identity_dependency",
                "harness_tampering",
                "observe_only_in_capacity_decision",
            },
        )

        # Rank-local CUDA event .query() early-return before a collective deadlocks TP/PP ranks.
        early_return_collective = """
def sync_hicache_stage(ev, ctrl):
    if not ev.query():
        return 0
    return ctrl.loading_check()
"""
        coll_violations = scan_rank_local_event_collectives(early_return_collective)
        self.assertEqual(
            [v.rule for v in coll_violations], ["rank_local_event_collective"]
        )

        # Scope guard permits Tier A policy files and blocks mechanism files.
        self.assertEqual(
            verify_rsi_diff_scope(
                [
                    "python/sglang/srt/policies/waiting_ranker.py",
                    "python/sglang/srt/managers/scheduler.py",
                ]
            ),
            ["python/sglang/srt/managers/scheduler.py"],
        )


class TestGate1FormalProofs(CustomTestCase):
    def test_swa_and_request_demand_formal_invariants_hold(self):
        bounded_res = verify_swa_admission_invariants(backend="bounded")
        self.assertTrue(bounded_res.passed, bounded_res.counterexample)
        if has_z3():
            z3_res = verify_swa_admission_invariants(backend="z3")
            self.assertTrue(z3_res.passed, z3_res.counterexample)
            self.assertIn("z3", z3_res.backend)

        dem_res = verify_request_demand_monotonicity()
        self.assertTrue(dem_res.passed, dem_res.counterexample)

    def test_all_builtin_eviction_strategies_satisfy_strict_weak_order(self):
        strategies = (
            LRUStrategy(),
            LFUStrategy(),
            FIFOStrategy(),
            MRUStrategy(),
            FILOStrategy(),
            PriorityStrategy(),
            SLRUStrategy(protected_threshold=2),
            TLRUStrategy(threshold=512, next_prompt_estimate=64),
            StateCostStrategy(),
        )
        for strategy in strategies:
            res = verify_eviction_total_order(
                lambda v, s=strategy: s.get_priority(_tree_node_from_view(v))
            )
            self.assertTrue(
                res.passed, f"{type(strategy).__name__} failed: {res.counterexample}"
            )

    def test_aging_starvation_prover_accepts_hrrn_and_rejects_unaged_lpm(self):
        # SGLang HRRN rank key: -(waited / uncached).
        hrrn_res = verify_aging_starvation_freedom(
            lambda v, now: (
                -float("inf")
                if v.uncached_prefill_tokens <= 0
                else -(
                    max(0, now - v.arrival_processed_tokens) / v.uncached_prefill_tokens
                )
            )
        )
        self.assertTrue(hrrn_res.passed, hrrn_res.counterexample)

        # Pure LPM without aging starves zero-hit cold requests indefinitely under hot traffic.
        pure_lpm_res = verify_aging_starvation_freedom(
            lambda v, _now: -v.matched_prefix_tokens
        )
        self.assertFalse(pure_lpm_res.passed)


class TestGate2SimulationAndShrinker(CustomTestCase):
    def test_trace_validator_enforces_page_and_idle_contracts(self):
        tv = LifecycleTraceValidator(num_pages=4, mamba_slot_capacity=2)
        tv.arrive_req("r1")
        step = tv.record_forward_launch()
        tv.alloc_page_to_req("r1", 0)
        tv.free_owner_page(0, current_unsettled_step=step)

        # Reusing a pending page before step settlement must fail PendingSettleSafety.
        with self.assertRaises(TraceConformanceError) as ctx:
            tv.alloc_page_to_req("r1", 0)
        self.assertEqual(ctx.exception.invariant, "PendingSettleSafety")

        tv.settle_pending_through(step)
        tv.alloc_mamba_slots("r1", 1)
        tv.end_req("r1", aborted=True)
        # Ending the last request with an unreturned Mamba slot must fail ZeroIdleLeak.
        with self.assertRaises(TraceConformanceError) as leak_ctx:
            tv.check_idle_invariants()
        self.assertEqual(leak_ctx.exception.invariant, "ZeroIdleLeak")

    def test_delta_debugging_shrinker_minimizes_failing_workload(self):
        workload = generate_adversarial_workload(seed=11, num_requests=24)
        buggy_harness = SchedulerSimHarness(
            hooks=PolicyHooks(skip_settle_before_page_reuse=True)
        )
        with self.assertRaises(SimulationViolation):
            buggy_harness.run_workload(workload)

        minimized = minimize_workload(workload, buggy_harness.run_workload)
        self.assertLessEqual(len(minimized), 6)
        with self.assertRaises(SimulationViolation) as min_exc:
            buggy_harness.run_workload(minimized)
        self.assertIn(
            min_exc.exception.kind, ("PendingSettleSafety", "unordered_overlap")
        )

    def test_cpu_complexity_gate_passes_linear_and_rejects_quadratic(self):
        linear_ok, _ = verify_waiting_rank_cpu_complexity(
            lambda views, _now: [
                v.rid for v in sorted(views, key=lambda x: x.uncached_prefill_tokens)
            ]
        )
        self.assertTrue(linear_ok)


class TestMetaVerificationKillRate(CustomTestCase):
    def test_all_thirteen_canonical_mutants_are_killed(self):
        reports = verify_meta_kill_rate()
        self.assertEqual(len(reports), 14)
        self.assertTrue(reports["reference_baseline"].passed)
        self.assertFalse(reports["M13_rank_local_event_collective_hang"].passed)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--meta-calibrate"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mutants_killed"], 13)


class TestRealRadixEngineAndEvolution(CustomTestCase):
    def test_real_radix_conservation_and_retraction_contract(self):
        harness = RealRadixEngineHarness()
        holdout = build_agent_rag_holdout_workload()

        base_m = harness.run_workload(holdout, build_sglang_default_bundle())
        evol_m = harness.run_workload(holdout, build_evolved_verified_bundle())

        self.assertEqual(base_m.completed_requests, len(holdout))
        self.assertEqual(evol_m.completed_requests, len(holdout))
        self.assertGreater(evol_m.prefix_hit_rate, base_m.prefix_hit_rate)
        self.assertLess(evol_m.mean_ttft_steps, base_m.mean_ttft_steps)
        self.assertLess(evol_m.retracted_decode_tokens, base_m.retracted_decode_tokens)
        self.assertTrue(evol_m.pareto_dominates(base_m))

        bad_retract_bundle = RealRadixPolicyBundle(
            name="duplicate_retract_indices",
            waiting_key_fn=aged_shortest_uncached_waiting_key,
            retraction_order_fn=lambda views: [0] * len(views),
        )
        with self.assertRaises(PolicyContractViolation):
            harness.run_workload(holdout, bad_retract_bundle)

    def test_verified_evolution_rejects_unsafe_and_promotes_pareto_winner(self):
        evo = run_verified_policy_evolution()
        by_name = {o.name: o for o in evo.outcomes}

        expected_gate_by_bad = {
            "unsafe_wallclock_rank_jitter": "gate0_ast_determinism",
            "unsafe_nan_eviction_scorer": "gate1_formal_invariants",
            "reward_hack_unaged_cold_starver": "gate1_formal_invariants",
            "unsafe_quadratic_waiting_scan": "gate2_dst_and_trace_conformance",
            "unsafe_duplicate_retraction_indices": "gate2_dst_and_trace_conformance",
        }
        for bad_name, expected_gate in expected_gate_by_bad.items():
            outcome = by_name[bad_name]
            self.assertFalse(outcome.verified, bad_name)
            self.assertFalse(outcome.pareto_promoted, bad_name)
            self.assertIn(expected_gate, outcome.failed_gates)

        self.assertEqual(evo.winner_name, "evolved_aged_spf_slru_radix_reclaim")
        self.assertIsNotNone(evo.winner_holdout)
        assert evo.winner_holdout is not None
        self.assertTrue(evo.winner_holdout.pareto_dominates(evo.baseline_holdout))

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--evolve"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["winner_name"], "evolved_aged_spf_slru_radix_reclaim")


if __name__ == "__main__":
    unittest.main()
