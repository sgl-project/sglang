"""CPU unit tests for the DEP KV-cost best-fit ADP load balancer.

Tests pure algorithmic invariants, starvation protection, active-rank masking,
and skewed 16-DP-rank AgentX simulations proving lockstep tail-step reduction
against Round-Robin, Total-Requests, and pure min-KV Total-Tokens routing.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import random
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ROUTER_PATH = (
    _REPO_ROOT / "python" / "sglang" / "srt" / "managers" / "dp_kv_cost_router.py"
)


def _load_router_module():
    """Import dp_kv_cost_router directly without triggering GPU/torch imports."""
    spec = importlib.util.spec_from_file_location("dp_kv_cost_router", _ROUTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


router = _load_router_module()
KVCostModel = router.KVCostModel
select_best_fit_rank = router.select_best_fit_rank
plan_kv_cost_batch_placement = router.plan_kv_cost_batch_placement
plan_kv_cost_windowed_admission = router.plan_kv_cost_windowed_admission


# ---------------------------------------------------------------------------
# 1. Validation & edge cases
# ---------------------------------------------------------------------------


def test_cost_model_validation():
    with pytest.raises(ValueError):
        KVCostModel(req_cost_a=-1.0, kv_cost_b=1.0)
    with pytest.raises(ValueError):
        KVCostModel(req_cost_a=1.0, kv_cost_b=-0.1)
    with pytest.raises(ValueError):
        KVCostModel(req_cost_a=0.0, kv_cost_b=0.0)
    with pytest.raises(ValueError):
        KVCostModel(window_size=0)
    with pytest.raises(ValueError):
        KVCostModel(max_skipped_rounds=0)

    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)
    assert model.rank_cost(3, 10_000) == pytest.approx(3 * 2048.0 + 10_000.0)
    assert model.request_delta(-50) == pytest.approx(2048.0)


def test_select_best_fit_edge_cases():
    with pytest.raises(ValueError):
        select_best_fit_rank(1024, [], [])
    with pytest.raises(ValueError):
        select_best_fit_rank(1024, [0, 0], [0])
    with pytest.raises(ValueError):
        select_best_fit_rank(1024, [0, 0], [0, 0], active_ranks=[])

    # Draining / inactive ranks are strictly excluded.
    rank = select_best_fit_rank(
        4096,
        rank_kv_tokens=[0, 50_000, 10_000, 0],
        rank_num_requests=[0, 2, 1, 0],
        active_ranks=[1, 2],
    )
    assert rank == 2

    # Hard capacity cap excludes full ranks when open ranks exist.
    rank = select_best_fit_rank(
        4096,
        rank_kv_tokens=[1000, 50_000],
        rank_num_requests=[4, 2],
        max_requests_per_rank=4,
    )
    assert rank == 1

    # When all ranks hit cap, fallback picks least-loaded rank if allowed, else raises.
    rank = select_best_fit_rank(
        4096,
        rank_kv_tokens=[80_000, 20_000],
        rank_num_requests=[4, 4],
        max_requests_per_rank=4,
        allow_over_capacity_fallback=True,
    )
    assert rank == 1
    with pytest.raises(ValueError):
        select_best_fit_rank(
            4096,
            rank_kv_tokens=[80_000, 20_000],
            rank_num_requests=[4, 4],
            max_requests_per_rank=4,
            allow_over_capacity_fallback=False,
        )


# ---------------------------------------------------------------------------
# 2. Best-fit packing & request-count ceiling invariants
# ---------------------------------------------------------------------------


def test_best_fit_packs_under_ceiling_saving_empty_rank_for_long_prompt():
    """Core Best-Fit advantage over pure min-KV greedy (TOTAL_TOKENS).

    Initial state across 3 ranks:
      - rank 0: 1 req, 128K KV (current ceiling)
      - rank 1: 1 req, 40K KV
      - rank 2: 0 reqs, 0 KV (empty)
    Arriving sequence: 64K prompt, then 128K prompt.
      - Pure min-KV greedy places 64K on rank 2 (empty), then 128K lands on
        rank 1 (40K + 128K = 168K KV ceiling -> +31% straggler blowup).
      - Best-Fit places 64K on rank 1 (40K + 64K = 104K <= 128K, smallest slack
        under ceiling) when count_cap allows, leaving rank 2 empty for 128K!
    """
    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)
    loads = [128_000, 40_000, 0]
    counts = [1, 1, 0]

    # Place 64K with count_cap=2 (e.g., 2 incoming reqs across 3 ranks).
    r_64k = select_best_fit_rank(
        64_000, loads, counts, cost_model=model, count_cap=2
    )
    assert r_64k == 1
    loads[r_64k] += 64_000
    counts[r_64k] += 1

    # Now 128K arrives: lands cleanly on empty rank 2!
    r_128k = select_best_fit_rank(
        128_000, loads, counts, cost_model=model, count_cap=2
    )
    assert r_128k == 2
    loads[r_128k] += 128_000
    counts[r_128k] += 1

    max_cost_best_fit = max(model.rank_cost(c, k) for c, k in zip(counts, loads))
    assert max(loads) == 128_000
    assert max_cost_best_fit == pytest.approx(model.rank_cost(1, 128_000))

    # Compare against pure min-KV greedy on the exact same arrival order.
    g_loads = [128_000, 40_000, 0]
    g_counts = [1, 1, 0]
    for kv in (64_000, 128_000):
        r = min(range(3), key=lambda i: (g_loads[i], g_counts[i]))
        g_loads[r] += kv
        g_counts[r] += 1
    assert max(g_loads) == 168_000
    assert max(loads) < max(g_loads)


def test_count_cap_prevents_short_request_pileup_for_moe_max_len():
    """In lockstep DEP16 with MAX_LEN MoE padding, piling 15 short 2K reqs onto
    a single rank blows up max_reqs -> 15x MoE padding waste across all 16 ranks.
    """
    num_ranks = 16
    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)
    loads = [256_000] + [0] * (num_ranks - 1)
    counts = [1] + [0] * (num_ranks - 1)

    short_batch = [2048] * 16
    plan = plan_kv_cost_batch_placement(
        short_batch, loads, counts, cost_model=model
    )
    for idx, rank in plan:
        loads[rank] += short_batch[idx]
        counts[rank] += 1

    # Total reqs = 17 across 16 ranks -> count_cap = ceil(17 / 16) = 2.
    # No rank may exceed 2 requests!
    assert max(counts) <= 2
    assert sum(counts) == 17


def test_batch_largest_first_beats_ascending_arrival_order():
    """Ascending burst [2K..2K, 200K, 200K] across 4 ranks."""
    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)
    batch = [2048] * 6 + [200_000, 200_000]

    loads = [0] * 4
    counts = [0] * 4
    plan = plan_kv_cost_batch_placement(batch, loads, counts, cost_model=model)
    assert len(plan) == len(batch)
    for idx, rank in plan:
        loads[rank] += batch[idx]
        counts[rank] += 1

    # The two 200K prompts MUST sit on two distinct ranks (max KV == 200K,
    # NOT 400K), and all 4 ranks stay within 2 requests each.
    assert max(loads) <= 204_096
    assert max(counts) == 2


# ---------------------------------------------------------------------------
# 3. Windowed admission & starvation protection
# ---------------------------------------------------------------------------


def test_windowed_admission_starvation_guard():
    model = KVCostModel(
        req_cost_a=2048.0, kv_cost_b=1.0, window_size=8, max_skipped_rounds=10
    )
    # Candidate 0 is a huge 256K prompt that was skipped 10 times (forced!).
    # Candidates 1..7 are tiny 1K prompts.
    cand_kv = [256_000] + [1024] * 7
    cand_skipped = [10] + [0] * 7
    rank_kv = [32_000, 32_000, 32_000, 0]
    rank_reqs = [2, 2, 2, 0]

    plan = plan_kv_cost_windowed_admission(
        cand_kv,
        cand_skipped,
        rank_kv,
        rank_reqs,
        max_requests_per_rank=4,
        max_new_requests=2,
        cost_model=model,
    )
    assert len(plan) == 2
    # Forced aged candidate 0 MUST be admitted first, and placed on empty rank 3.
    assert plan[0] == (0, 3)


# ---------------------------------------------------------------------------
# 4. Skewed 16-DP-Rank AgentX Simulation (proving tail-step reduction)
# ---------------------------------------------------------------------------


def _sample_agentx_prompt_kv(rng: random.Random) -> int:
    """Heavy-tailed AgentX prompt KV distribution (2K to 256K tokens)."""
    u = rng.random()
    if u < 0.55:
        return rng.randint(2_048, 8_192)  # short tool turns
    if u < 0.82:
        return rng.randint(12_288, 49_152)  # medium multi-turn
    if u < 0.94:
        return rng.randint(65_536, 131_072)  # long agent trajectory
    return rng.randint(163_840, 262_144)  # monster 160K-256K context


def _simulate_dep16_streaming(policy: str, *, seed: int = 42) -> dict[str, float]:
    """Simulate 16-DP-rank lockstep DEP16 decode under skewed AgentX traffic.

    Every tick:
      - Completed requests depart (freeing their KV + slot).
      - A micro-burst of new prefill-completed decode requests arrives and is
        placed onto the 16 DP ranks by ``policy``.
      - All 16 ranks execute one lockstep decode step; step latency is governed
        by the straggler rank ``max_r (a * R_r + b * KV_r)`` AND MoE padding
        efficiency depends on ``max_r R_r / mean R``.
    """
    rng = random.Random(seed)
    num_ranks = 16
    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)
    max_reqs_per_rank = 32

    # Per-rank active requests: list of [current_kv, remaining_decode_steps]
    active: list[list[list[int]]] = [[] for _ in range(num_ranks)]
    rr_cursor = 0

    step_tail_costs: list[float] = []
    kv_imbalances: list[float] = []
    req_padding_ratios: list[float] = []

    num_ticks = 300
    for tick in range(num_ticks):
        # 1. Generate burst arrivals (heavier early ramp, steady arrivals after).
        burst_size = 16 if tick < 16 else rng.randint(2, 10)
        arrivals = [
            (_sample_agentx_prompt_kv(rng), rng.randint(25, 90))
            for _ in range(burst_size)
        ]

        rank_kv = [sum(req[0] for req in active[r]) for r in range(num_ranks)]
        rank_reqs = [len(active[r]) for r in range(num_ranks)]

        # 2. Route arrivals according to policy.
        if policy == "kv_cost_best_fit":
            plan = plan_kv_cost_batch_placement(
                [kv for kv, _ in arrivals],
                rank_kv,
                rank_reqs,
                cost_model=model,
                max_requests_per_rank=max_reqs_per_rank,
            )
            for idx, target_rank in plan:
                kv, dec_steps = arrivals[idx]
                active[target_rank].append([kv, dec_steps])
        else:
            for kv, dec_steps in arrivals:
                if policy == "round_robin":
                    target_rank = rr_cursor % num_ranks
                    rr_cursor += 1
                elif policy == "total_requests":
                    target_rank = min(range(num_ranks), key=lambda r: (rank_reqs[r], r))
                elif policy == "total_tokens":
                    target_rank = min(
                        range(num_ranks), key=lambda r: (rank_kv[r], rank_reqs[r], r)
                    )
                else:
                    raise ValueError(f"Unknown policy: {policy}")
                active[target_rank].append([kv, dec_steps])
                rank_kv[target_rank] += kv
                rank_reqs[target_rank] += 1

        # 3. Measure lockstep decode step across all 16 DP ranks.
        step_kv = [sum(req[0] for req in active[r]) for r in range(num_ranks)]
        step_reqs = [len(active[r]) for r in range(num_ranks)]
        step_costs = [
            model.rank_cost(step_reqs[r], step_kv[r]) for r in range(num_ranks)
        ]
        max_cost = max(step_costs)
        mean_kv = sum(step_kv) / num_ranks
        mean_reqs = sum(step_reqs) / num_ranks

        if tick >= 16 and mean_kv > 0 and mean_reqs > 0:
            step_tail_costs.append(max_cost)
            kv_imbalances.append(max(step_kv) / mean_kv)
            req_padding_ratios.append(max(step_reqs) / mean_reqs)

        # 4. Advance decode step (+5 tokens/step for DFlash2 AL~5) and retire done.
        for r in range(num_ranks):
            next_reqs = []
            for req in active[r]:
                req[0] += 5
                req[1] -= 1
                if req[1] > 0:
                    next_reqs.append(req)
            active[r] = next_reqs

    sorted_tail = sorted(step_tail_costs)
    p95_idx = min(len(sorted_tail) - 1, int(0.95 * len(sorted_tail)))
    return {
        "mean_tail_cost": sum(step_tail_costs) / len(step_tail_costs),
        "p95_tail_cost": sorted_tail[p95_idx],
        "mean_kv_imbalance": sum(kv_imbalances) / len(kv_imbalances),
        "mean_req_padding_ratio": sum(req_padding_ratios) / len(req_padding_ratios),
    }


def test_dep16_agentx_simulation_reduces_tail_step_cost():
    """Prove KV-cost Best-Fit significantly reduces DEP16 lockstep tail step
    cost vs Round-Robin and Total-Requests, AND cuts MoE MAX_LEN request
    imbalance vs pure min-KV Total-Tokens."""
    rr = _simulate_dep16_streaming("round_robin", seed=2026)
    tr = _simulate_dep16_streaming("total_requests", seed=2026)
    tt = _simulate_dep16_streaming("total_tokens", seed=2026)
    bf = _simulate_dep16_streaming("kv_cost_best_fit", seed=2026)

    # Massive tail-step cost reduction vs Round-Robin (current PD decode default!)
    # and Total-Requests.
    rr_reduction = 1.0 - (bf["mean_tail_cost"] / rr["mean_tail_cost"])
    tr_reduction = 1.0 - (bf["mean_tail_cost"] / tr["mean_tail_cost"])
    assert rr_reduction >= 0.25, (
        f"Expected >=25% mean tail-step reduction vs round_robin, got {rr_reduction:.1%} "
        f"(bf={bf}, rr={rr})"
    )
    assert tr_reduction >= 0.25, (
        f"Expected >=25% mean tail-step reduction vs total_requests, got {tr_reduction:.1%} "
        f"(bf={bf}, tr={tr})"
    )
    assert bf["p95_tail_cost"] < rr["p95_tail_cost"] * 0.78
    assert bf["mean_kv_imbalance"] < rr["mean_kv_imbalance"] * 0.75

    # Strictly better or equal tail cost AND strictly lower request-count padding
    # ratio than pure min-KV TOTAL_TOKENS (which ignores req_cost_a and count_cap).
    assert bf["mean_tail_cost"] <= tt["mean_tail_cost"]
    assert bf["mean_req_padding_ratio"] < tt["mean_req_padding_ratio"]


def test_dep16_burst_makespan_beats_all_baselines():
    """Single skewed 64-req AgentX burst onto idle 16 DP ranks."""
    rng = random.Random(107)
    burst = [_sample_agentx_prompt_kv(rng) for _ in range(64)]
    num_ranks = 16
    model = KVCostModel(req_cost_a=2048.0, kv_cost_b=1.0)

    def eval_cost(assign_ranks: list[int]) -> tuple[float, int]:
        kv = [0] * num_ranks
        reqs = [0] * num_ranks
        for tok, r in zip(burst, assign_ranks):
            kv[r] += tok
            reqs[r] += 1
        max_c = max(model.rank_cost(reqs[r], kv[r]) for r in range(num_ranks))
        return max_c, max(reqs)

    # Round-Robin
    rr_cost, _ = eval_cost([i % num_ranks for i in range(len(burst))])

    # Pure min-KV greedy (TOTAL_TOKENS, arrival order)
    tt_kv = [0] * num_ranks
    tt_reqs = [0] * num_ranks
    tt_assign = []
    for tok in burst:
        r = min(range(num_ranks), key=lambda i: (tt_kv[i], tt_reqs[i]))
        tt_assign.append(r)
        tt_kv[r] += tok
        tt_reqs[r] += 1
    tt_cost, tt_max_reqs = eval_cost(tt_assign)

    # KV-Cost Best-Fit batch placement (largest-first + Best-Fit + count_cap)
    plan = plan_kv_cost_batch_placement(
        burst, [0] * num_ranks, [0] * num_ranks, cost_model=model
    )
    bf_assign = [0] * len(burst)
    for idx, r in plan:
        bf_assign[idx] = r
    bf_cost, bf_max_reqs = eval_cost(bf_assign)

    assert bf_cost < rr_cost * 0.65
    assert bf_cost < tt_cost
    assert bf_max_reqs <= math.ceil(len(burst) / num_ranks)
    assert bf_max_reqs < tt_max_reqs


# ---------------------------------------------------------------------------
# 5. Wiring verification across SGLang controller / args / snapshot files
# ---------------------------------------------------------------------------


def test_sglang_wiring_syntax_and_symbols():
    """Verify modified SGLang files parse cleanly and expose kv_cost_best_fit."""
    dpc_path = (
        _REPO_ROOT
        / "python"
        / "sglang"
        / "srt"
        / "managers"
        / "data_parallel_controller.py"
    )
    snap_path = (
        _REPO_ROOT / "python" / "sglang" / "srt" / "managers" / "load_snapshot.py"
    )
    parallel_path = (
        _REPO_ROOT / "python" / "sglang" / "srt" / "arg_groups" / "fields" / "parallel.py"
    )
    environ_path = _REPO_ROOT / "python" / "sglang" / "srt" / "environ.py"

    for path in (dpc_path, snap_path, parallel_path, environ_path, _ROUTER_PATH):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    dpc_src = dpc_path.read_text(encoding="utf-8")
    assert "KV_COST_BEST_FIT" in dpc_src
    assert "kv_cost_best_fit_scheduler" in dpc_src
    assert "dispatch_batch_kv_cost" in dpc_src

    assert '"kv_cost_best_fit"' in snap_path.read_text(encoding="utf-8")
    assert '"kv_cost_best_fit"' in parallel_path.read_text(encoding="utf-8")
    environ_src = environ_path.read_text(encoding="utf-8")
    assert "SGLANG_DP_KV_ROUTER_REQ_COST_A" in environ_src
    assert "SGLANG_DP_KV_ROUTER_KV_COST_B" in environ_src
