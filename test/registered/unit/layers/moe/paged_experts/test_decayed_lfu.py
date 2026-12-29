import math
import random
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.moe_hook import handle_moe_kernel_config
from sglang.srt.layers.moe.paged_experts.residency import (
    MIN_PRIORITY,
    PRIORITY_REBASE_LOG2,
    STEP_RENORM_THRESHOLD,
    DecayedLFUPolicy,
    DeviceResidency,
    LRUPolicy,
    make_policy,
    plan_waves,
    validate_decay_half_life,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_decayed_weights(
    history: dict[int, list[int]], step: int, half_life: float
) -> dict[int, float]:
    """Direct exponential decay sum sum_{t_i} 2^{-(step - t_i)/half_life} in float64."""
    return {
        e: sum(2.0 ** (-(step - t) / half_life) for t in times)
        for e, times in history.items()
    }


def _f32(x: float) -> float:
    return struct.unpack("=f", struct.pack("=f", x))[0]


def _bf16_to_f32(x: float) -> float:
    """Round float to IEEE bfloat16 (round-to-nearest-even) and widen back to float32."""
    bits = struct.unpack("=I", struct.pack("=f", _f32(x)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        return struct.unpack("=f", struct.pack("=I", bits & 0xFFFF0000))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("=f", struct.pack("=I", rounded))[0]


def _simulate_decide_decayed_lfu_kernel(
    *,
    topk: list[int],
    num_experts: int,
    num_slots: int,
    step: list[int],
    slot_expert: list[int],
    expert_slot: list[int],
    slot_lastuse: list[int],
    slot_priority: list[float],
    priority_base: list[int],
    half_life: float,
) -> list[tuple[int, int]]:
    """Bit-faithful float32 CPU simulation of ``paged_experts_decide_kernel<true>``."""
    inv_hl = _f32(1.0 / half_life)
    next_step = step[0] + 1
    u = _f32(_f32(float(next_step - priority_base[0])) * inv_hl)
    if next_step >= STEP_RENORM_THRESHOLD:
        if u > 0.0:
            for s in range(num_slots):
                slot_priority[s] = _f32(
                    max(_f32(slot_priority[s] - u), _f32(MIN_PRIORITY))
                )
        for s in range(num_slots):
            slot_lastuse[s] = 0
        now = 1
        step[0] = 1
        priority_base[0] = 1
        u = 0.0
    else:
        now = next_step
        step[0] = now
        if u >= _f32(PRIORITY_REBASE_LOG2):
            shift = u
            priority_base[0] = now
            u = 0.0
            for s in range(num_slots):
                slot_priority[s] = _f32(
                    max(_f32(slot_priority[s] - shift), _f32(MIN_PRIORITY))
                )

    for e in topk:
        if 0 <= e < num_experts:
            s = expert_slot[e]
            if s >= 0:
                slot_lastuse[s] = now

    for s in range(num_slots):
        if slot_lastuse[s] == now:
            p = slot_priority[s]
            hi = p if p >= u else u
            diff = _f32(abs(_f32(p - u)))
            add = (
                _f32(math.log2(_f32(1.0 + _f32(math.pow(2.0, -diff)))))
                if diff < 25.0
                else 0.0
            )
            slot_priority[s] = _f32(hi + add)

    misses = [
        i for i, e in enumerate(topk) if 0 <= e < num_experts and expert_slot[e] < 0
    ]
    loads: list[tuple[int, int]] = []
    for idx in misses:
        e = topk[idx]
        if e < 0 or e >= num_experts or expert_slot[e] >= 0:
            continue
        victim = num_slots
        lowest = float("inf")
        for s in range(num_slots):
            if slot_lastuse[s] != now:
                prio = slot_priority[s]
                if prio < lowest or (prio == lowest and s < victim):
                    lowest = prio
                    victim = s
        if victim == num_slots:
            continue
        old = slot_expert[victim]
        if old >= 0:
            expert_slot[old] = -1
        slot_expert[victim] = e
        expert_slot[e] = victim
        slot_lastuse[victim] = now
        slot_priority[victim] = u
        loads.append((e, victim))
    return loads


def _simulate_precopy_plan_decayed_lfu_kernel(
    *,
    logits: list[float],
    top_k: int,
    margin: float,
    max_copies: int,
    num_experts: int,
    num_slots: int,
    step: list[int],
    slot_expert: list[int],
    expert_slot: list[int],
    slot_lastuse: list[int],
    slot_priority: list[float],
    last: list[int],
    last_stamp: list[int],
    counts: list[int],
) -> list[tuple[int, int]]:
    """Bit-faithful float32/bf16 CPU simulation of ``paged_experts_precopy_plan_kernel<true>``."""
    now = step[0]
    then = last_stamp[0]
    tally_used = 0
    tally_wasted = 0
    for t in range(num_slots):
        e = last[t]
        if e < 0:
            continue
        sl = expert_slot[e] if e < num_experts else -1
        was_used = sl >= 0 and (
            slot_lastuse[sl] > 0 if then > now else slot_lastuse[sl] > then
        )
        if was_used:
            tally_used += 1
        else:
            tally_wasted += 1
        last[t] = -1

    bf16_logits = [_bf16_to_f32(v) for v in logits[:num_experts]]
    remaining = [(bf16_logits[i], i) for i in range(num_experts)]
    best_val: list[float] = []
    best_idx: list[int] = []
    taken = [False] * num_experts
    for _ in range(top_k + 1):
        bv = float("-inf")
        bi = (1 << 31) - 1
        for val, idx in remaining:
            if taken[idx]:
                continue
            if val > bv or (val == bv and idx < bi):
                bv, bi = val, idx
        best_val.append(bv)
        best_idx.append(bi)
        if 0 <= bi < num_experts:
            taken[bi] = True

    denom = 0.0
    for x in bf16_logits:
        denom = _f32(denom + _f32(math.exp(_f32(x - best_val[0]))))

    margin_f32 = _f32(margin)
    pred_margin: list[float] = []
    pred_slot: list[int] = []
    keep = [False] * num_slots
    for i in range(top_k):
        a, b = best_val[i], best_val[top_k]
        num = _f32(
            _f32(math.exp(_f32(a - best_val[0])))
            - _f32(math.exp(_f32(b - best_val[0])))
        )
        pred_margin.append(_f32(num / denom))
        e = best_idx[i]
        sl = expert_slot[e] if 0 <= e < num_experts else -1
        pred_slot.append(sl)
        if sl >= 0:
            keep[sl] = True

    plan: list[tuple[int, int]] = []
    skipped = 0
    for j in range(top_k):
        if len(plan) >= max_copies:
            break
        e = best_idx[j]
        if e < 0 or e >= num_experts:
            continue
        if not (pred_margin[j] > margin_f32) or pred_slot[j] >= 0:
            skipped += 1
            continue
        victim = num_slots
        lowest = float("inf")
        for sl in range(num_slots):
            if not keep[sl]:
                prio = slot_priority[sl]
                if prio < lowest or (prio == lowest and sl < victim):
                    lowest = prio
                    victim = sl
        if victim == num_slots:
            break
        old = slot_expert[victim]
        if old >= 0:
            expert_slot[old] = -1
        slot_expert[victim] = e
        expert_slot[e] = victim
        slot_lastuse[victim] = now
        slot_priority[victim] = _f32(MIN_PRIORITY)
        last[len(plan)] = e
        keep[victim] = True
        plan.append((e, victim))

    last_stamp[0] = now
    counts[0] += len(plan)
    counts[1] += tally_used
    counts[2] += tally_wasted
    counts[3] += skipped
    return plan


class TestDecayedLFUPolicy(CustomTestCase):
    def test_retains_hot_expert_against_recent_one_shot_scan(self):
        """A repeatedly used expert survives eviction over a single-use recent expert."""
        policy = DecayedLFUPolicy(4, half_life=16.0)  # slots start holding 0, 1, 2, 3
        # Warm up expert 0 over several steps so it accumulates high decayed frequency.
        for _ in range(5):
            policy.place([0, 1])
        # Step 6: touch experts 2 and 3 once (more recent than 0/1 after step 7).
        policy.place([2, 3])
        # Step 7: miss on expert 4 -> must evict 2 (lowest priority + lowest slot tie), not 0 or 1.
        wave = policy.place([4])
        self.assertEqual(wave.loads, [(4, 2)])
        self.assertIn(0, policy.resident)
        self.assertIn(1, policy.resident)
        self.assertNotIn(2, policy.resident)

    def test_deduplicates_multiple_tokens_routing_to_same_expert_in_one_step(self):
        """Repeated occurrences of an expert in one step add +1 once, not +count."""
        p_single = DecayedLFUPolicy(4, half_life=16.0)
        p_dup = DecayedLFUPolicy(4, half_life=16.0)
        p_single.place([0, 1])
        p_dup.place([0, 0, 0, 1, 1])
        self.assertEqual(p_single.slot_expert, p_dup.slot_expert)
        for a, b in zip(p_single.slot_priority, p_dup.slot_priority):
            self.assertAlmostEqual(a, b, places=12)

    def test_matches_exact_exponential_decay_order_over_random_trace(self):
        """Log-scaled priorities induce the exact same victim order as direct float64 decay."""
        rng = random.Random(42)
        num_experts, num_slots, half_life = 32, 8, 16.0
        policy = DecayedLFUPolicy(num_slots, half_life=half_life)
        # Track exact hit steps per currently resident expert (initial residents entered at step 0).
        resident_hits: dict[int, list[int]] = {e: [0] for e in range(num_slots)}

        for step in range(1, 201):
            batch = [
                rng.randrange(num_experts) for _ in range(rng.randint(1, num_slots))
            ]
            distinct = list(dict.fromkeys(batch))
            # Check reference victims before calling place().
            ref_resident = dict(policy.resident)
            busy_experts = {e for e in distinct if e in resident_hits}
            for e in busy_experts:
                resident_hits[e].append(step)
            expected_loads = []
            for e in distinct:
                if e in resident_hits:
                    continue
                weights = _reference_decayed_weights(resident_hits, step, half_life)
                candidates = [
                    (weights[ex], sl, ex)
                    for ex, sl in ref_resident.items()
                    if ex not in busy_experts
                ]
                _, victim_slot, victim_expert = min(
                    candidates, key=lambda x: (x[0], x[1])
                )
                del resident_hits[victim_expert]
                del ref_resident[victim_expert]
                resident_hits[e] = [step]
                ref_resident[e] = victim_slot
                busy_experts.add(e)
                expected_loads.append((e, victim_slot))

            wave = policy.place(batch)
            self.assertEqual(wave.loads, expected_loads)
            self.assertEqual(set(policy.resident), set(resident_hits))

    def test_plan_waves_advances_clock_once_per_step_and_covers_all_experts(self):
        policy = DecayedLFUPolicy(4, half_life=16.0)
        waves = plan_waves(policy=policy, distinct=list(range(10)))
        self.assertEqual([len(w.experts) for w in waves], [4, 4, 2])
        self.assertEqual([e for w in waves for e in w.experts], list(range(10)))
        self.assertEqual(policy.step, 1)
        for w in waves:
            self.assertEqual(len(set(w.slots)), len(w.slots))

        # Empty step (all padding) still returns one empty wave and advances step by 1.
        empty_waves = plan_waves(policy=policy, distinct=[])
        self.assertEqual(len(empty_waves), 1)
        self.assertEqual(empty_waves[0].experts, [])
        self.assertEqual(policy.step, 2)

    def test_epoch_rebasing_preserves_precision_and_eviction_decisions(self):
        """Crossing PRIORITY_REBASE_LOG2 rebases priorities without changing victim order."""
        half_life = 2.0
        rebase_step = int(PRIORITY_REBASE_LOG2 * half_life)  # 1024
        policy = DecayedLFUPolicy(4, half_life=half_life)
        # Fast-forward to just before rebase with distinct priorities.
        policy.load_state(
            slot_expert=[0, 1, 2, 3],
            slot_lastuse=[rebase_step - 2, rebase_step - 3, rebase_step - 1, 0],
            slot_priority=[
                PRIORITY_REBASE_LOG2 - 0.5,
                PRIORITY_REBASE_LOG2 - 2.0,
                PRIORITY_REBASE_LOG2 - 1.0,
                0.0,
            ],
            step=rebase_step - 1,
            priority_base=0,
        )
        # Next step triggers rebase at step == rebase_step.
        wave = policy.place([0, 5])
        self.assertEqual(policy.priority_base, rebase_step)
        # Slot 3 had lowest priority (0.0 -> shifted to -512.0), so it must be evicted.
        self.assertEqual(wave.loads, [(5, 3)])
        # Newly inserted expert 5 sits at u == 0.0; slot 0 had 511.5 - 512.0 = -0.5 + hit -> log2(2^-0.5 + 1).
        self.assertAlmostEqual(policy.slot_priority[3], 0.0, places=6)
        expected_slot0 = math.log2(1.0 + 2.0 ** (-0.5))
        self.assertAlmostEqual(policy.slot_priority[0], expected_slot0, places=6)
        self.assertGreaterEqual(min(policy.slot_priority), MIN_PRIORITY)

    def test_device_residency_round_trips_decayed_lfu_state(self):
        """Host-planned steps preserve exact decayed-LFU priorities and epoch across device state."""
        state = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device="cpu",
            replacement_policy="decayed_lfu",
            decay_half_life=16.0,
        )
        state.slot_expert.copy_(torch.tensor([9, 2, 7, 5], dtype=torch.int32))
        state.slot_lastuse.copy_(torch.tensor([6, 3, 8, 4], dtype=torch.int32))
        state.slot_priority.copy_(
            torch.tensor([2.5, -1.25, 4.0, 0.5], dtype=torch.float32)
        )
        state.step.fill_(12)
        state.priority_base.fill_(4)

        policy = make_policy(4, replacement_policy="decayed_lfu", decay_half_life=16.0)
        counts = torch.zeros(17, dtype=torch.int32)
        counts[11] = 2

        got_counts = state.load_into(policy, counts)
        self.assertEqual(got_counts, counts.tolist())
        self.assertEqual(policy.step, 12)
        self.assertEqual(policy.priority_base, 4)
        self.assertEqual(policy.slot_expert, [9, 2, 7, 5])
        for got, exp in zip(policy.slot_priority, [2.5, -1.25, 4.0, 0.5]):
            self.assertAlmostEqual(got, exp, places=6)

        # Place expert 11 -> must evict slot 1 (priority -1.25, expert 2).
        wave = policy.place([11])
        self.assertEqual(wave.loads, [(11, 1)])
        state.store_from(policy)

        self.assertEqual(state.slot_expert.tolist(), [9, 11, 7, 5])
        self.assertEqual(state.slot_lastuse.tolist(), [6, 13, 8, 4])
        self.assertEqual(int(state.step), 13)
        self.assertEqual(int(state.priority_base), 4)
        self.assertEqual(state.expert_slot[[9, 11, 7, 5, 2]].tolist(), [0, 1, 2, 3, -1])
        # Inserted priority at step 13 with base 4, half_life 16: (13 - 4) / 16 = 0.5625
        self.assertAlmostEqual(float(state.slot_priority[1]), 9.0 / 16.0, places=6)

    def test_decayed_lfu_reduces_page_ins_vs_lru_on_hot_plus_scan_workload(self):
        """Under a skewed working set mixed with cold scan traffic, decayed-LFU beats LRU."""
        rng = random.Random(7)
        num_experts, num_slots, top_k, batch = 128, 32, 4, 4
        hot_pool = list(range(24))
        cold_pool = list(range(24, num_experts))

        lru = LRUPolicy(num_slots)
        lfu = DecayedLFUPolicy(num_slots, half_life=16.0)
        lru_loads = lfu_loads = 0
        for _ in range(400):
            experts = []
            for _ in range(batch):
                # 70% routed to hot working set, 30% cold one-off experts.
                for _ in range(top_k):
                    pool = hot_pool if rng.random() < 0.7 else cold_pool
                    experts.append(rng.choice(pool))
            distinct = list(dict.fromkeys(experts))
            lru_loads += sum(len(w.loads) for w in plan_waves(lru, distinct))
            lfu_loads += sum(len(w.loads) for w in plan_waves(lfu, distinct))

        self.assertLess(lfu_loads, lru_loads)

    def test_precopy_plan_kernel_bit_faithful_cpu_simulation(self):
        """Bit-faithful float32/bf16 CPU model of precopy_plan_kernel<true> + decide_kernel<true>."""
        num_experts, num_slots, top_k, half_life = 32, 8, 3, 16.0
        step = [10]
        priority_base = [0]
        slot_expert = list(range(num_slots))
        expert_slot = [-1] * num_experts
        for s, e in enumerate(slot_expert):
            expert_slot[e] = s
        slot_lastuse = [10] * num_slots
        # Slot 0 has the lowest priority (-5.0) BUT will be top-k predicted -> must be protected!
        # Slots 3 and 5 tie at -2.0 -> lowest non-predicted slot index (slot 3) must be evicted first.
        slot_priority = [_f32(p) for p in (-5.0, 4.0, 3.0, -2.0, 2.0, -2.0, 0.5, 0.25)]
        last = [-1] * num_slots
        last_stamp = [0]
        counts = [0, 0, 0, 0]

        # Predict experts 0 (resident, highest logit -> skipped & protected),
        # 20 (missing, high margin), and 21 (missing, high margin).
        logits = [-10.0] * num_experts
        logits[0] = 10.5
        logits[20] = 10.0
        logits[21] = 9.5

        plan = _simulate_precopy_plan_decayed_lfu_kernel(
            logits=logits,
            top_k=top_k,
            margin=0.0,
            max_copies=2,
            num_experts=num_experts,
            num_slots=num_slots,
            step=step,
            slot_expert=slot_expert,
            expert_slot=expert_slot,
            slot_lastuse=slot_lastuse,
            slot_priority=slot_priority,
            last=last,
            last_stamp=last_stamp,
            counts=counts,
        )
        # Slot 0 is protected as predicted; slots 3 then 5 (tie broken to lower slot) are victims.
        self.assertEqual(plan, [(20, 3), (21, 5)])
        self.assertEqual(slot_expert[0], 0)
        self.assertEqual(slot_expert[3], 20)
        self.assertEqual(slot_expert[5], 21)
        self.assertEqual(slot_priority[3], _f32(MIN_PRIORITY))
        self.assertEqual(slot_priority[5], _f32(MIN_PRIORITY))
        self.assertEqual(slot_lastuse[3], 10)
        self.assertEqual(slot_lastuse[5], 10)
        self.assertEqual(counts, [2, 0, 0, 1])  # 2 planned, 1 resident skipped

        # Verify host DecayedLFUPolicy matches when loaded from post-precopy state.
        host_policy = DecayedLFUPolicy(num_slots, half_life=half_life)
        host_policy.load_state(
            slot_expert=slot_expert,
            slot_lastuse=slot_lastuse,
            slot_priority=slot_priority,
            step=step[0],
            priority_base=priority_base[0],
        )

        # Next decide hits pre-copied expert 20 (slot 3) and misses on expert 25;
        # expert 21 (slot 5) is a wasted pre-copy -> must be evicted FIRST for expert 25!
        decide_loads = _simulate_decide_decayed_lfu_kernel(
            topk=[20, 20, 25],
            num_experts=num_experts,
            num_slots=num_slots,
            step=step,
            slot_expert=slot_expert,
            expert_slot=expert_slot,
            slot_lastuse=slot_lastuse,
            slot_priority=slot_priority,
            priority_base=priority_base,
            half_life=half_life,
        )
        host_wave = host_policy.place([20, 20, 25])
        self.assertEqual(decide_loads, [(25, 5)])
        self.assertEqual(host_wave.loads, decide_loads)
        # Expert 20 hit promoted cleanly from MIN_PRIORITY to exact u = 11/16 (frequency 1.0, no double-count).
        expected_u = _f32(11.0 / half_life)
        self.assertEqual(slot_priority[3], expected_u)
        self.assertAlmostEqual(host_policy.slot_priority[3], 11.0 / half_life, places=6)
        # Newly loaded expert 25 replaced wasted pre-copy in slot 5 (leaving slot 0 untouched).
        self.assertEqual(slot_expert[5], 25)
        self.assertEqual(expert_slot[21], -1)
        self.assertEqual(slot_priority[5], expected_u)
        self.assertEqual(slot_expert[0], 0)

        # Subsequent precopy tallies the previous plan: expert 20 used (+1), expert 21 wasted (+1).
        _simulate_precopy_plan_decayed_lfu_kernel(
            logits=[-10.0] * num_experts,
            top_k=1,
            margin=0.5,
            max_copies=1,
            num_experts=num_experts,
            num_slots=num_slots,
            step=step,
            slot_expert=slot_expert,
            expert_slot=expert_slot,
            slot_lastuse=slot_lastuse,
            slot_priority=slot_priority,
            last=last,
            last_stamp=last_stamp,
            counts=counts,
        )
        self.assertEqual(counts[1], 1)  # used
        self.assertEqual(counts[2], 1)  # wasted

        # Cold pre-copy stays clamped at MIN_PRIORITY across an epoch rebase and promotes to 0.0 on hit.
        rebase_step = int(PRIORITY_REBASE_LOG2 * half_life)
        step[0] = rebase_step - 1
        priority_base[0] = 0
        slot_priority[2] = _f32(MIN_PRIORITY)
        slot_expert[2] = 28
        expert_slot[2] = -1
        expert_slot[28] = 2
        slot_lastuse[2] = rebase_step - 1
        loads_after_rebase = _simulate_decide_decayed_lfu_kernel(
            topk=[28],
            num_experts=num_experts,
            num_slots=num_slots,
            step=step,
            slot_expert=slot_expert,
            expert_slot=expert_slot,
            slot_lastuse=slot_lastuse,
            slot_priority=slot_priority,
            priority_base=priority_base,
            half_life=half_life,
        )
        self.assertEqual(loads_after_rebase, [])
        self.assertEqual(priority_base[0], rebase_step)
        self.assertEqual(slot_priority[2], 0.0)

    def test_cpu_and_fp32_device_residency_exact_parity_on_near_equal_priorities(self):
        """Regression: FP32 canonical arithmetic keeps CPU policy, DeviceResidency handoff,
        and GPU kernel simulator 100% aligned on near-equal priority tie-breaks."""
        half_life = 16.0
        num_experts, num_slots = 8, 3

        p_cpu = DecayedLFUPolicy(num_slots, half_life=half_life)
        p_handoff = DecayedLFUPolicy(num_slots, half_life=half_life)
        dr = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device=torch.device("cpu"),
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        # Simulator mirrors paged_experts_decide_kernel<true> in FP32.
        sim_step = [0]
        sim_base = [0]
        sim_slot_expert = list(range(num_slots))
        sim_expert_slot = [0, 1, 2] + [-1] * (num_experts - num_slots)
        sim_slot_lastuse = [0] * num_slots
        sim_slot_priority = [0.0] * num_slots

        trace = [[0]] + [[2]] * 384 + [[0, 1], [3]]
        for step_idx, batch in enumerate(trace, start=1):
            w_cpu = p_cpu.place(batch)
            w_ho = p_handoff.place(batch)
            # Perform host<->DeviceResidency roundtrip right before the critical eviction step.
            if step_idx == 386:
                dr.store_from(p_handoff)
                dr.load_into(p_handoff, torch.zeros(num_experts, dtype=torch.int32))
            sim_loads = _simulate_decide_decayed_lfu_kernel(
                topk=batch,
                num_experts=num_experts,
                num_slots=num_slots,
                step=sim_step,
                slot_expert=sim_slot_expert,
                expert_slot=sim_expert_slot,
                slot_lastuse=sim_slot_lastuse,
                slot_priority=sim_slot_priority,
                priority_base=sim_base,
                half_life=half_life,
            )
            self.assertEqual(w_cpu.loads, w_ho.loads)
            self.assertEqual(w_cpu.loads, sim_loads)
            self.assertEqual(p_cpu.slot_expert, p_handoff.slot_expert)
            self.assertEqual(p_cpu.slot_expert, sim_slot_expert)
            self.assertEqual(p_cpu.slot_priority, p_handoff.slot_priority)
            self.assertEqual(p_cpu.slot_priority, sim_slot_priority)

        # At step 386 both slots 0 and 1 round to 24.125f in IEEE-754 float32,
        # so lowest-slot tie-break deterministically evicts slot 0 on step 387.
        self.assertEqual(p_cpu.slot_expert[0], 3)

    def test_synthetic_near_int32_max_overflow_renormalizes_cleanly_on_cpu(self):
        """Regression: crossing STEP_RENORM_THRESHOLD and INT32_MAX preserves relative
        priorities and never overflows int32 in DeviceResidency.store_from."""
        int32_max = (1 << 31) - 1
        half_life = 16.0
        for init_step, init_base, expect_clamped_tie in (
            (STEP_RENORM_THRESHOLD - 2, STEP_RENORM_THRESHOLD - 10, False),
            (int32_max - 1, int32_max - 8, False),
            (int32_max, int32_max - 8, False),
            (int32_max, int32_max - 8190, False),
            # Extreme synthetic delta (2^31 steps without prior rebase): all slots decay
            # past MIN_PRIORITY and tie cleanly at MIN_PRIORITY without overflow.
            (int32_max, 0, True),
        ):
            with self.subTest(init_step=init_step, init_base=init_base):
                policy = DecayedLFUPolicy(4, half_life=half_life)
                # Slot 0 hottest, slot 3 coldest, slot 2 second coldest.
                policy.load_state(
                    slot_expert=[0, 1, 2, 3],
                    slot_lastuse=[
                        init_step,
                        init_step - 1,
                        init_step - 2,
                        init_step - 3,
                    ],
                    slot_priority=[10.0, 6.0, 2.0, -1.0],
                    step=init_step,
                    priority_base=init_base,
                )
                dr = DeviceResidency(
                    num_experts=16,
                    num_slots=4,
                    device=torch.device("cpu"),
                    replacement_policy="decayed_lfu",
                    decay_half_life=half_life,
                )
                # Advance across the boundary including a miss.
                wave1 = policy.place([0, 4])
                if expect_clamped_tie:
                    self.assertEqual(wave1.loads, [(4, 1)])
                else:
                    # Coldest slot 3 must be evicted while hot slots 0, 1 survive.
                    self.assertEqual(wave1.loads, [(4, 3)])
                self.assertLess(policy.step, STEP_RENORM_THRESHOLD)
                self.assertLess(policy.priority_base, STEP_RENORM_THRESHOLD)
                self.assertGreaterEqual(policy.step, 1)
                self.assertGreaterEqual(policy.priority_base, 1)
                # DeviceResidency.store_from / load_into must succeed without int32 overflow.
                dr.store_from(policy)
                reloaded = DecayedLFUPolicy(4, half_life=half_life)
                dr.load_into(reloaded, torch.zeros(16, dtype=torch.int32))
                self.assertEqual(reloaded.step, policy.step)
                self.assertEqual(reloaded.priority_base, policy.priority_base)
                self.assertEqual(reloaded.slot_expert, policy.slot_expert)
                self.assertEqual(reloaded.slot_priority, policy.slot_priority)

                # Multi-wave across boundary also stays consistent (wave 1 advance_step=False).
                policy.load_state(
                    slot_expert=[0, 1, 2, 3],
                    slot_lastuse=[int32_max, int32_max, int32_max, int32_max],
                    slot_priority=[10.0, 6.0, 2.0, -1.0],
                    step=int32_max,
                    priority_base=int32_max - 4,
                )
                waves = plan_waves(policy, [0, 1, 2, 3, 5, 6])
                self.assertEqual(len(waves), 2)
                self.assertEqual(policy.step, 1)
                self.assertEqual(policy.priority_base, 1)
                dr.store_from(policy)

        # LRU DeviceResidency.store_from also handles near-INT32_MAX _step safely.
        lru_dr = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device=torch.device("cpu"),
            replacement_policy="lru",
        )
        lru_policy = LRUPolicy(4)
        lru_dr._step = int32_max - 1
        lru_dr.store_from(lru_policy)
        self.assertLess(int(lru_dr.step.item()), STEP_RENORM_THRESHOLD)

    def test_validation_and_factory_guards(self):
        with self.assertRaises(ValueError):
            make_policy(4, replacement_policy="invalid")
        # Boundary values just inside the valid range must be accepted.
        for good_hl in (1.0 / 511.0, 0.5, 16.0, 1e6):
            with self.subTest(good_hl=good_hl):
                self.assertEqual(validate_decay_half_life(good_hl), float(good_hl))
        bad_half_lives = (
            0.0,
            -4.0,
            float("inf"),
            float("nan"),
            1e-40,
            1e-38,
            1e-37,
            1e-4,
            1.0 / PRIORITY_REBASE_LOG2,
            1.0 / PRIORITY_REBASE_LOG2 + 1e-18,
            1e40,
            True,
        )
        for bad_hl in bad_half_lives:
            with self.subTest(bad_hl=bad_hl):
                with self.assertRaises(ValueError):
                    validate_decay_half_life(bad_hl)
                with self.assertRaises(ValueError):
                    DecayedLFUPolicy(4, half_life=bad_hl)
                with self.assertRaises(ValueError):
                    DeviceResidency(
                        num_experts=8,
                        num_slots=4,
                        device="cpu",
                        replacement_policy="decayed_lfu",
                        decay_half_life=bad_hl,
                    )

        def _cfg(**overrides):
            base = dict(
                enable_paged_experts=False,
                paged_experts_enable_disk=False,
                paged_experts_host_memory_gb=None,
                paged_experts_replacement_policy="lru",
                paged_experts_decay_half_life=16.0,
            )
            base.update(overrides)
            return SimpleNamespace(**base)

        with patch(
            "sglang.srt.arg_groups.moe_hook.resolving_view",
            return_value=_cfg(
                enable_paged_experts=True,
                paged_experts_replacement_policy="unknown_policy",
            ),
        ):
            with self.assertRaisesRegex(ValueError, "paged-experts-replacement-policy"):
                handle_moe_kernel_config(SimpleNamespace())

        with patch(
            "sglang.srt.arg_groups.moe_hook.resolving_view",
            return_value=_cfg(paged_experts_replacement_policy="decayed_lfu"),
        ):
            with self.assertRaisesRegex(ValueError, "requires --enable-paged-experts"):
                handle_moe_kernel_config(SimpleNamespace())

        with patch(
            "sglang.srt.arg_groups.moe_hook.resolving_view",
            return_value=_cfg(paged_experts_decay_half_life=8.0),
        ):
            with self.assertRaisesRegex(ValueError, "requires --enable-paged-experts"):
                handle_moe_kernel_config(SimpleNamespace())

        for bad_hl in bad_half_lives:
            with patch(
                "sglang.srt.arg_groups.moe_hook.resolving_view",
                return_value=_cfg(
                    enable_paged_experts=True,
                    paged_experts_replacement_policy="decayed_lfu",
                    paged_experts_decay_half_life=bad_hl,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError, "paged-experts-decay-half-life"
                ):
                    handle_moe_kernel_config(SimpleNamespace())

    def test_large_decay_half_life_emits_non_fatal_warning(self):
        class _StopAfterPagedExpertsValidation(Exception):
            pass

        def _run_paged_experts_validation(**overrides):
            base = dict(
                enable_paged_experts=True,
                paged_experts_enable_disk=False,
                paged_experts_host_memory_gb=None,
                paged_experts_replacement_policy="decayed_lfu",
                paged_experts_decay_half_life=16.0,
            )
            base.update(overrides)
            with (
                patch(
                    "sglang.srt.arg_groups.moe_hook.resolving_view",
                    return_value=SimpleNamespace(**base),
                ),
                patch(
                    "sglang.srt.arg_groups.moe_hook.run_post_process_pass",
                    side_effect=_StopAfterPagedExpertsValidation,
                ),
            ):
                with self.assertRaises(_StopAfterPagedExpertsValidation):
                    handle_moe_kernel_config(SimpleNamespace())

        for large_hl in (64.0, 128.0):
            with self.subTest(large_hl=large_hl):
                with self.assertLogs(
                    "sglang.srt.arg_groups.moe_hook", level="WARNING"
                ) as logs:
                    _run_paged_experts_validation(
                        paged_experts_decay_half_life=large_hl
                    )
                self.assertTrue(
                    any("8-32 steps" in msg and ">= 64" in msg for msg in logs.output),
                    logs.output,
                )

        no_warn_cases = (
            dict(paged_experts_decay_half_life=8.0),
            dict(paged_experts_decay_half_life=16.0),
            dict(paged_experts_decay_half_life=32.0),
            dict(paged_experts_decay_half_life=63.9),
            dict(
                paged_experts_replacement_policy="lru",
                paged_experts_decay_half_life=128.0,
            ),
            dict(
                enable_paged_experts=False,
                paged_experts_replacement_policy="lru",
                paged_experts_decay_half_life=16.0,
            ),
        )
        for case in no_warn_cases:
            with self.subTest(case=case):
                with patch(
                    "sglang.srt.arg_groups.moe_hook.logger.warning"
                ) as mock_warn:
                    _run_paged_experts_validation(**case)
                mock_warn.assert_not_called()


class TestDecayedLFUExecutorFusedHostCopy(CustomTestCase):
    def test_device_executor_forwards_fused_host_copy_to_decayed_lfu_and_skips_gather(
        self,
    ):
        from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor
        from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        for fused in (True, False):
            with self.subTest(fused_host_copy=fused):
                residency = DeviceResidency(
                    num_experts=8,
                    num_slots=4,
                    device="cpu",
                    replacement_policy="decayed_lfu",
                    decay_half_life=8.0,
                )
                gather_calls = []
                resolve_calls = []

                class _Store(HostExpertStore):
                    def __init__(self):
                        pass

                    def gather(self, *, src, dst, count):
                        gather_calls.append((src, dst, count))

                    def resolve_pending(self):
                        resolve_calls.append(True)

                seen_ids = []

                class _BaseMethod:
                    def apply(self, *, layer, dispatch_output):
                        seen_ids.append(dispatch_output.topk_output.topk_ids.clone())
                        return SimpleNamespace(
                            hidden_states=dispatch_output.hidden_states.clone()
                        )

                class _Contract:
                    def finish(self, *, merged, hidden_states, routed_scaling_factor):
                        return merged

                executor = DeviceExecutor(
                    base_method=_BaseMethod(),
                    store=_Store(),
                    residency=residency,
                    contract=_Contract(),
                    routed_scaling_factor=1.0,
                )
                executor.fused_host_copy = fused

                dispatch_output = StandardDispatchOutput(
                    hidden_states=torch.zeros(2, 4),
                    hidden_states_scale=None,
                    topk_output=StandardTopKOutput(
                        topk_weights=torch.ones(2, 2),
                        topk_ids=torch.tensor([[0, 5], [1, 6]], dtype=torch.int32),
                        router_logits=None,
                    ),
                )
                decided = []

                def _fake_decide_decayed_lfu(
                    topk,
                    topk_weights,
                    step,
                    slot_expert,
                    expert_slot,
                    slot_lastuse,
                    slot_priority,
                    priority_base,
                    half_life,
                    src,
                    dst,
                    count,
                    run_ids,
                    run_w,
                    host_ids=False,
                ):
                    decided.append(
                        (
                            slot_priority is residency.slot_priority,
                            priority_base is residency.priority_base,
                            half_life,
                            host_ids,
                        )
                    )
                    run_ids.copy_(
                        torch.tensor(
                            [0, 9 if host_ids else 2, 1, 10 if host_ids else 3],
                            dtype=torch.int32,
                        )
                    )
                    run_w.copy_(topk_weights)

                with (
                    patch(
                        "sglang.kernels.ops.moe.paged_experts.paged_experts_decide_decayed_lfu",
                        side_effect=_fake_decide_decayed_lfu,
                    ),
                    patch(
                        "sglang.kernels.ops.moe.paged_experts.paged_experts_decide",
                        side_effect=AssertionError("LRU decide must not be called"),
                    ),
                ):
                    executor.run(
                        layer=SimpleNamespace(), dispatch_output=dispatch_output
                    )

                self.assertEqual(decided, [(True, True, 8.0, fused)])
                if fused:
                    self.assertEqual(gather_calls, [])
                    self.assertEqual(resolve_calls, [])
                    self.assertEqual(seen_ids[0].tolist(), [[0, 9], [1, 10]])
                else:
                    self.assertEqual(len(gather_calls), 1)
                    self.assertEqual(len(resolve_calls), 1)
                    self.assertEqual(seen_ids[0].tolist(), [[0, 2], [1, 3]])

    def test_eager_executor_zeroes_count_and_syncs_decayed_lfu_with_fused_host_copy(
        self,
    ):
        import contextlib

        from sglang.srt.layers.moe.paged_experts.executor import EagerExecutor
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        residency = DeviceResidency(
            num_experts=8,
            num_slots=4,
            device="cpu",
            replacement_policy="decayed_lfu",
            decay_half_life=8.0,
        )
        # Slot 0 is hot, slot 1 is coldest, and count starts non-zero from a prior device step.
        residency.slot_priority.copy_(torch.tensor([10.0, -5.0, 2.0, 3.0]))
        residency.count.fill_(3)
        policy = DecayedLFUPolicy(4, half_life=8.0)

        page_in_calls = []

        class _Store:
            @contextlib.contextmanager
            def host_planned(self):
                yield

            def in_host_rows(self):
                return frozenset()

            def page_in(self, *, layer, loads):
                page_in_calls.append(list(loads))

        observed_counts = []

        class _BaseMethod:
            def apply(self, *, layer, dispatch_output):
                observed_counts.append(int(residency.count.item()))
                return SimpleNamespace(
                    hidden_states=dispatch_output.hidden_states.clone()
                )

        class _Contract:
            combines = False

            def compacts(self, base_method, layer, dispatch_output):
                return False

            def finish(self, *, merged, hidden_states, routed_scaling_factor):
                return merged

        executor = EagerExecutor(
            base_method=_BaseMethod(),
            store=_Store(),
            policy=policy,
            contract=_Contract(),
            num_experts=8,
            routed_scaling_factor=1.0,
            device_residency=residency,
        )
        executor.fused_host_copy = True

        dispatch_output = StandardDispatchOutput(
            hidden_states=torch.zeros(1, 4),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.ones(1, 2),
                topk_ids=torch.tensor([[0, 5]], dtype=torch.int32),
                router_logits=None,
            ),
        )
        executor.run(layer=SimpleNamespace(), dispatch_output=dispatch_output)

        self.assertEqual(page_in_calls, [[(5, 1)]])
        self.assertEqual(observed_counts, [0])
        self.assertEqual(int(residency.count.item()), 0)
        self.assertEqual(int(residency.step.item()), 1)
        # Coldest slot 1 was evicted for expert 5 while hot slot 0 stayed resident.
        self.assertEqual(residency.slot_expert.tolist(), [0, 5, 2, 3])
        self.assertEqual(int(residency.expert_slot[5].item()), 1)
        self.assertEqual(int(residency.expert_slot[1].item()), -1)
        self.assertAlmostEqual(
            float(residency.slot_priority[1].item()), 1.0 / 8.0, places=5
        )

    def test_method_build_enables_decayed_lfu_device_executor_for_fused_host_copy_without_graphs(
        self,
    ):
        from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

        bound_calls = []

        class _Store:
            host = {"w13_weight": torch.zeros(8, 2, 2)}

            def bind(self, layer, *, device_planned):
                bound_calls.append(device_planned)

        class _Format:
            def runner_method(self, base_method):
                return base_method

        method = PagedExpertsMoEMethod(
            base_method=SimpleNamespace(),
            expert_format=_Format(),
            num_experts=8,
            num_resident=4,
            graphs=False,
            replacement_policy="decayed_lfu",
            decay_half_life=8.0,
        )
        method.store = _Store()
        layer = SimpleNamespace(w13_weight=torch.zeros(4, 2, 2))

        with patch.object(method, "_fuse_host_copy", return_value=None) as mock_fuse:
            method._build(layer)

        self.assertEqual(mock_fuse.call_count, 1)
        self.assertEqual(bound_calls, [True])
        self.assertIsInstance(method.policy, DecayedLFUPolicy)
        self.assertEqual(method.policy.half_life, 8.0)
        self.assertIsNotNone(method.device_executor)
        self.assertTrue(method.device_executor.fused_host_copy)
        self.assertTrue(method.executor.fused_host_copy)
        self.assertIs(
            method.executor.device_residency, method.device_executor.residency
        )
        self.assertTrue(method.device_executor.residency.is_decayed_lfu)
        self.assertEqual(method.device_executor.residency.decay_half_life, 8.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDecayedLFUCudaKernels(CustomTestCase):
    def test_decide_kernel_host_ids_marks_only_paged_in_entries(self):
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_decide_decayed_lfu,
        )

        num_experts, num_slots, half_life = 64, 16, 4.0
        routings = {
            "none missing": [0, 1, 2, 3, 4, 5, 6, 7],
            "all missing": [16, 17, 18, 19, 20, 21, 22, 23],
            "mixed": [0, 40, 41, 3, 5, 42, 63, 7],
            "duplicate missing": [50, 1, 50, 2, 50, 3, 50, 4],
            "padding": [0, 40, -1, 3, 41, -1, -1, -1],
        }
        weights = torch.rand(8, dtype=torch.float32, device="cuda")

        for name, routing in routings.items():
            with self.subTest(routing=name):
                topk = torch.tensor(routing, dtype=torch.int32, device="cuda")
                copy_first = DeviceResidency(
                    num_experts=num_experts,
                    num_slots=num_slots,
                    device="cuda",
                    replacement_policy="decayed_lfu",
                    decay_half_life=half_life,
                )
                fused = DeviceResidency(
                    num_experts=num_experts,
                    num_slots=num_slots,
                    device="cuda",
                    replacement_policy="decayed_lfu",
                    decay_half_life=half_life,
                )
                ids_s = torch.empty_like(topk)
                w_s = torch.empty_like(weights)
                ids_f = torch.empty_like(topk)
                w_f = torch.empty_like(weights)

                paged_experts_decide_decayed_lfu(
                    topk,
                    weights,
                    copy_first.step,
                    copy_first.slot_expert,
                    copy_first.expert_slot,
                    copy_first.slot_lastuse,
                    copy_first.slot_priority,
                    copy_first.priority_base,
                    half_life,
                    copy_first.src,
                    copy_first.dst,
                    copy_first.count,
                    ids_s,
                    w_s,
                    host_ids=False,
                )
                paged_experts_decide_decayed_lfu(
                    topk,
                    weights,
                    fused.step,
                    fused.slot_expert,
                    fused.expert_slot,
                    fused.slot_lastuse,
                    fused.slot_priority,
                    fused.priority_base,
                    half_life,
                    fused.src,
                    fused.dst,
                    fused.count,
                    ids_f,
                    w_f,
                    host_ids=True,
                )

                for attr in (
                    "step",
                    "src",
                    "dst",
                    "count",
                    "slot_expert",
                    "expert_slot",
                    "slot_lastuse",
                    "slot_priority",
                    "priority_base",
                ):
                    self.assertTrue(
                        torch.equal(getattr(copy_first, attr), getattr(fused, attr)),
                        attr,
                    )
                self.assertTrue(torch.equal(w_s, w_f))
                n = int(copy_first.count.item())
                paged_in = set(copy_first.src[:n].tolist())
                want = [
                    num_slots + e if e in paged_in else s
                    for e, s in zip(routing, ids_s.tolist())
                ]
                self.assertEqual(ids_f.tolist(), want)

        # Multi-step priority buildup + rebase boundary parity with host_ids=True.
        copy_first = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        fused = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        rebase_step = int(PRIORITY_REBASE_LOG2 * half_life)
        for state in (copy_first, fused):
            state.step.fill_(rebase_step - 2)
            state.slot_priority.copy_(
                torch.arange(num_slots, dtype=torch.float32, device="cuda") * 10.0
            )
        gen = torch.Generator().manual_seed(77)
        for _ in range(6):
            topk = torch.randint(
                0, num_experts, (8,), generator=gen, dtype=torch.int32
            ).cuda()
            topk[1] = topk[0]
            topk[-1] = -1
            w = torch.rand((8,), generator=gen, dtype=torch.float32).cuda()
            ids_s, w_s = torch.empty_like(topk), torch.empty_like(w)
            ids_f, w_f = torch.empty_like(topk), torch.empty_like(w)
            paged_experts_decide_decayed_lfu(
                topk,
                w,
                copy_first.step,
                copy_first.slot_expert,
                copy_first.expert_slot,
                copy_first.slot_lastuse,
                copy_first.slot_priority,
                copy_first.priority_base,
                half_life,
                copy_first.src,
                copy_first.dst,
                copy_first.count,
                ids_s,
                w_s,
                host_ids=False,
            )
            paged_experts_decide_decayed_lfu(
                topk,
                w,
                fused.step,
                fused.slot_expert,
                fused.expert_slot,
                fused.slot_lastuse,
                fused.slot_priority,
                fused.priority_base,
                half_life,
                fused.src,
                fused.dst,
                fused.count,
                ids_f,
                w_f,
                host_ids=True,
            )
            self.assertTrue(torch.equal(copy_first.slot_priority, fused.slot_priority))
            self.assertTrue(torch.equal(copy_first.priority_base, fused.priority_base))
            self.assertTrue(torch.equal(copy_first.slot_expert, fused.slot_expert))
            n = int(copy_first.count.item())
            paged_in = set(copy_first.src[:n].tolist())
            want = [
                num_slots + e if e in paged_in else s
                for e, s in zip(topk.tolist(), ids_s.tolist())
            ]
            self.assertEqual(ids_f.tolist(), want)

    def test_decide_kernel_matches_host_policy_including_duplicates_and_rebase(self):
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_decide_decayed_lfu,
        )

        num_experts, num_slots, half_life = 64, 16, 4.0
        state = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        host_policy = DecayedLFUPolicy(num_slots, half_life=half_life)
        gen = torch.Generator().manual_seed(123)

        # Include a step that crosses the rebase boundary as well as normal + duplicate + padded steps.
        rebase_step = int(PRIORITY_REBASE_LOG2 * half_life)
        for idx in range(40):
            if idx == 30:
                # Jump state right before rebase to verify GPU rebase parity with host.
                priorities = [float(i) * 10.0 for i in range(num_slots)]
                host_policy.load_state(
                    slot_expert=host_policy.slot_expert,
                    slot_lastuse=host_policy.slot_lastuse,
                    slot_priority=priorities,
                    step=rebase_step - 1,
                    priority_base=0,
                )
                state.store_from(host_policy)

            num_entries = num_slots
            topk = torch.randint(
                0, num_experts, (num_entries,), generator=gen, dtype=torch.int32
            )
            # Duplicate first entry and mark last entry as padding (-1).
            topk[1] = topk[0]
            topk[-1] = -1
            weights = torch.rand((num_entries,), generator=gen, dtype=torch.float32)

            run_ids = torch.empty(num_entries, dtype=torch.int32, device="cuda")
            run_w = torch.empty(num_entries, dtype=torch.float32, device="cuda")
            paged_experts_decide_decayed_lfu(
                topk.cuda(),
                weights.cuda(),
                state.step,
                state.slot_expert,
                state.expert_slot,
                state.slot_lastuse,
                state.slot_priority,
                state.priority_base,
                half_life,
                state.src,
                state.dst,
                state.count,
                run_ids,
                run_w,
            )

            valid = [int(e) for e in topk.tolist() if 0 <= e < num_experts]
            wave = host_policy.place(valid)

            n = int(state.count.item())
            gpu_loads = list(zip(state.src[:n].tolist(), state.dst[:n].tolist()))
            self.assertEqual(gpu_loads, wave.loads)
            self.assertEqual(state.slot_expert.tolist(), host_policy.slot_expert)
            self.assertEqual(int(state.step.item()), host_policy.step)
            self.assertEqual(int(state.priority_base.item()), host_policy.priority_base)
            torch.testing.assert_close(
                state.slot_priority.cpu(),
                torch.tensor(host_policy.slot_priority, dtype=torch.float32),
                atol=1e-3,
                rtol=1e-4,
            )
            # Padded entry gets slot 0 and weight 0.
            self.assertEqual(int(run_ids[-1].item()), 0)
            self.assertEqual(float(run_w[-1].item()), 0.0)

    def test_precopy_plan_evicts_lowest_priority_and_inserts_cold(self):
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_decide_decayed_lfu,
            paged_experts_precopy_plan_decayed_lfu,
        )

        num_experts, num_slots, top_k, half_life = 32, 8, 2, 16.0
        state = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        # Slot 3 has lowest priority; slots 0..2, 4..7 are hotter.
        prios = torch.tensor(
            [5.0, 4.0, 3.0, -2.0, 2.0, 1.0, 0.5, 0.25],
            dtype=torch.float32,
            device="cuda",
        )
        state.slot_priority.copy_(prios)
        state.step.fill_(10)

        logits = torch.full((num_experts,), -10.0, dtype=torch.bfloat16, device="cuda")
        logits[20] = 10.0  # strong predicted missing expert
        logits[0] = 9.0  # already resident
        src = torch.zeros(num_slots, dtype=torch.int32, device="cuda")
        dst = torch.zeros(num_slots, dtype=torch.int32, device="cuda")
        count = torch.zeros(1, dtype=torch.int32, device="cuda")
        last = torch.full((num_slots,), -1, dtype=torch.int32, device="cuda")
        last_stamp = torch.zeros(1, dtype=torch.int32, device="cuda")
        counts = torch.zeros(4, dtype=torch.int32, device="cuda")

        paged_experts_precopy_plan_decayed_lfu(
            logits,
            top_k,
            0.0,
            2,
            state.step,
            state.slot_expert,
            state.expert_slot,
            state.slot_lastuse,
            state.slot_priority,
            src,
            dst,
            count,
            last,
            last_stamp,
            counts,
        )
        self.assertEqual(int(count.item()), 1)
        self.assertEqual(int(src[0].item()), 20)
        self.assertEqual(int(dst[0].item()), 3)  # lowest-priority slot chosen
        self.assertLessEqual(float(state.slot_priority[3].item()), MIN_PRIORITY + 1.0)

        # When the next decide actually uses expert 20, it promotes cleanly to exact u = 11/16 (no double-count).
        run_ids = torch.empty(1, dtype=torch.int32, device="cuda")
        run_w = torch.empty(1, dtype=torch.float32, device="cuda")
        paged_experts_decide_decayed_lfu(
            torch.tensor([20], dtype=torch.int32, device="cuda"),
            torch.tensor([1.0], dtype=torch.float32, device="cuda"),
            state.step,
            state.slot_expert,
            state.expert_slot,
            state.slot_lastuse,
            state.slot_priority,
            state.priority_base,
            half_life,
            state.src,
            state.dst,
            state.count,
            run_ids,
            run_w,
        )
        self.assertEqual(int(state.count.item()), 0)  # already resident via pre-copy
        self.assertAlmostEqual(
            float(state.slot_priority[3].item()), 11.0 / 16.0, places=5
        )

    def test_gpu_decide_exact_parity_on_near_equal_and_near_int32_max(self):
        """Real CUDA kernel regression for near-equal tie-breaks and INT32_MAX renormalization."""
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_decide,
            paged_experts_decide_decayed_lfu,
        )

        # 1. Exact Codex near-equal priority trace: GPU kernel matches CPU DecayedLFUPolicy.
        half_life = 16.0
        num_experts, num_slots = 8, 3
        state = DeviceResidency(
            num_experts=num_experts,
            num_slots=num_slots,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        host_policy = DecayedLFUPolicy(num_slots, half_life=half_life)
        trace = [[0]] + [[2]] * 384 + [[0, 1], [3]]
        for batch in trace:
            topk = torch.tensor(batch, dtype=torch.int32, device="cuda")
            weights = torch.ones(len(batch), dtype=torch.float32, device="cuda")
            run_ids = torch.empty(len(batch), dtype=torch.int32, device="cuda")
            run_w = torch.empty(len(batch), dtype=torch.float32, device="cuda")
            paged_experts_decide_decayed_lfu(
                topk,
                weights,
                state.step,
                state.slot_expert,
                state.expert_slot,
                state.slot_lastuse,
                state.slot_priority,
                state.priority_base,
                half_life,
                state.src,
                state.dst,
                state.count,
                run_ids,
                run_w,
            )
            wave = host_policy.place(batch)
            n = int(state.count.item())
            gpu_loads = list(zip(state.src[:n].tolist(), state.dst[:n].tolist()))
            self.assertEqual(gpu_loads, wave.loads)
            self.assertEqual(state.slot_expert.tolist(), host_policy.slot_expert)
        self.assertEqual(state.slot_expert[0].item(), 3)

        # 2. Synthetic near-INT32_MAX state on GPU (Decayed-LFU): zero overflow, exact victim & CPU parity.
        int32_max = (1 << 31) - 1
        ov_state = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        ov_host = DecayedLFUPolicy(4, half_life=half_life)
        ov_host.load_state(
            slot_expert=[0, 1, 2, 3],
            slot_lastuse=[int32_max, int32_max - 1, int32_max - 2, int32_max - 3],
            slot_priority=[10.0, 6.0, 2.0, -1.0],
            step=int32_max,
            priority_base=int32_max - 8,
        )
        ov_state.store_from(ov_host)
        for batch in ([0, 4], [1, 5], [0, 4, 1, 6]):
            topk = torch.tensor(batch, dtype=torch.int32, device="cuda")
            weights = torch.ones(len(batch), dtype=torch.float32, device="cuda")
            run_ids = torch.empty(len(batch), dtype=torch.int32, device="cuda")
            run_w = torch.empty(len(batch), dtype=torch.float32, device="cuda")
            paged_experts_decide_decayed_lfu(
                topk,
                weights,
                ov_state.step,
                ov_state.slot_expert,
                ov_state.expert_slot,
                ov_state.slot_lastuse,
                ov_state.slot_priority,
                ov_state.priority_base,
                half_life,
                ov_state.src,
                ov_state.dst,
                ov_state.count,
                run_ids,
                run_w,
            )
            wave = ov_host.place(batch)
            n = int(ov_state.count.item())
            gpu_loads = list(zip(ov_state.src[:n].tolist(), ov_state.dst[:n].tolist()))
            self.assertEqual(gpu_loads, wave.loads)
            self.assertEqual(ov_state.slot_expert.tolist(), ov_host.slot_expert)
            self.assertEqual(int(ov_state.step.item()), ov_host.step)
            self.assertEqual(int(ov_state.priority_base.item()), ov_host.priority_base)
            self.assertGreaterEqual(int(ov_state.step.item()), 1)
            self.assertLess(int(ov_state.step.item()), STEP_RENORM_THRESHOLD)
            torch.testing.assert_close(
                ov_state.slot_priority.cpu(),
                torch.tensor(ov_host.slot_priority, dtype=torch.float32),
                atol=1e-5,
                rtol=1e-5,
            )

        # 3. Synthetic near-INT32_MAX state on GPU (LRU): no signed wrap, oldest slot evicted.
        lru_state = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device="cuda",
            replacement_policy="lru",
        )
        lru_state.step.fill_(int32_max)
        lru_state.slot_lastuse.copy_(
            torch.tensor(
                [int32_max, int32_max - 1, int32_max - 2, int32_max - 3],
                dtype=torch.int32,
                device="cuda",
            )
        )
        topk = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
        weights = torch.ones(2, dtype=torch.float32, device="cuda")
        run_ids = torch.empty(2, dtype=torch.int32, device="cuda")
        run_w = torch.empty(2, dtype=torch.float32, device="cuda")
        paged_experts_decide(
            topk,
            weights,
            lru_state.step,
            lru_state.slot_expert,
            lru_state.expert_slot,
            lru_state.slot_lastuse,
            lru_state.src,
            lru_state.dst,
            lru_state.count,
            run_ids,
            run_w,
        )
        self.assertEqual(int(lru_state.count.item()), 1)
        self.assertEqual(int(lru_state.dst[0].item()), 3)  # oldest slot 3 evicted
        self.assertGreater(int(lru_state.step.item()), 0)
        self.assertLess(int(lru_state.step.item()), STEP_RENORM_THRESHOLD)

        # 4. Precopy tally across step clock renormalization: a precopied expert
        # that was used on the renormalization step (then == STEP_RENORM_THRESHOLD,
        # now == 1, slot_lastuse == 1) must be tallied as used (counts[1]), not wasted.
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_precopy_plan_decayed_lfu,
        )

        pc_state = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device="cuda",
            replacement_policy="decayed_lfu",
            decay_half_life=half_life,
        )
        pc_state.step.fill_(STEP_RENORM_THRESHOLD)
        pc_state.priority_base.fill_(STEP_RENORM_THRESHOLD - 4)
        pc_state.slot_lastuse.copy_(
            torch.tensor(
                [
                    STEP_RENORM_THRESHOLD,
                    STEP_RENORM_THRESHOLD - 1,
                    STEP_RENORM_THRESHOLD - 2,
                    STEP_RENORM_THRESHOLD - 3,
                ],
                dtype=torch.int32,
                device="cuda",
            )
        )
        # Simulate previous precopy plan having placed expert 0 at last_stamp=STEP_RENORM_THRESHOLD,
        # followed by decide() hitting expert 0 (triggering renorm: step -> 1, slot_lastuse[0] -> 1).
        last = torch.tensor([0, -1, -1, -1], dtype=torch.int32, device="cuda")
        last_stamp = torch.tensor(
            [STEP_RENORM_THRESHOLD], dtype=torch.int32, device="cuda"
        )
        counts = torch.zeros(4, dtype=torch.int32, device="cuda")
        topk0 = torch.tensor([0], dtype=torch.int32, device="cuda")
        w0 = torch.ones(1, dtype=torch.float32, device="cuda")
        r_ids = torch.empty(1, dtype=torch.int32, device="cuda")
        r_w = torch.empty(1, dtype=torch.float32, device="cuda")
        paged_experts_decide_decayed_lfu(
            topk0,
            w0,
            pc_state.step,
            pc_state.slot_expert,
            pc_state.expert_slot,
            pc_state.slot_lastuse,
            pc_state.slot_priority,
            pc_state.priority_base,
            half_life,
            pc_state.src,
            pc_state.dst,
            pc_state.count,
            r_ids,
            r_w,
        )
        self.assertEqual(int(pc_state.step.item()), 1)
        self.assertEqual(int(pc_state.slot_lastuse[0].item()), 1)

        logits = torch.zeros(16, dtype=torch.bfloat16, device="cuda")
        paged_experts_precopy_plan_decayed_lfu(
            logits,
            1,
            0.5,
            1,
            pc_state.step,
            pc_state.slot_expert,
            pc_state.expert_slot,
            pc_state.slot_lastuse,
            pc_state.slot_priority,
            pc_state.src,
            pc_state.dst,
            pc_state.count,
            last,
            last_stamp,
            counts,
        )
        # counts = [planned, used, wasted, skipped]
        self.assertEqual(int(counts[1].item()), 1)
        self.assertEqual(int(counts[2].item()), 0)

        # 5. LRU precopy tally across step clock renormalization: LRU shifts old
        # timestamps to <= kLruRenormTargetStep - 1 (not 0), so an UNUSED precopied
        # expert (expert 1, stamped at STEP_RENORM_THRESHOLD - 1 -> shifted to
        # kLruRenormTargetStep - 1) must be tallied as wasted, while a USED one
        # (expert 0 -> stamped at kLruRenormTargetStep) must be tallied as used.
        from sglang.kernels.ops.moe.paged_experts import paged_experts_precopy_plan

        lru_pc_state = DeviceResidency(
            num_experts=16,
            num_slots=4,
            device="cuda",
            replacement_policy="lru",
        )
        lru_then = STEP_RENORM_THRESHOLD - 1
        lru_pc_state.step.fill_(lru_then)
        lru_pc_state.slot_lastuse.copy_(
            torch.tensor(
                [lru_then, lru_then, lru_then - 2, lru_then - 3],
                dtype=torch.int32,
                device="cuda",
            )
        )
        lru_last = torch.tensor([0, 1, -1, -1], dtype=torch.int32, device="cuda")
        lru_last_stamp = torch.tensor([lru_then], dtype=torch.int32, device="cuda")
        lru_counts = torch.zeros(4, dtype=torch.int32, device="cuda")
        paged_experts_decide(
            topk0,
            w0,
            lru_pc_state.step,
            lru_pc_state.slot_expert,
            lru_pc_state.expert_slot,
            lru_pc_state.slot_lastuse,
            lru_pc_state.src,
            lru_pc_state.dst,
            lru_pc_state.count,
            r_ids,
            r_w,
        )
        lru_target_step = 1 << 28
        self.assertEqual(int(lru_pc_state.step.item()), lru_target_step)
        self.assertEqual(int(lru_pc_state.slot_lastuse[0].item()), lru_target_step)
        self.assertEqual(int(lru_pc_state.slot_lastuse[1].item()), lru_target_step - 1)

        paged_experts_precopy_plan(
            logits,
            1,
            0.5,
            1,
            lru_pc_state.step,
            lru_pc_state.slot_expert,
            lru_pc_state.expert_slot,
            lru_pc_state.slot_lastuse,
            lru_pc_state.src,
            lru_pc_state.dst,
            lru_pc_state.count,
            lru_last,
            lru_last_stamp,
            lru_counts,
        )
        # Expert 0 was used (1) and expert 1 was unused/wasted (1).
        self.assertEqual(int(lru_counts[1].item()), 1)
        self.assertEqual(int(lru_counts[2].item()), 1)


if __name__ == "__main__":
    unittest.main()
