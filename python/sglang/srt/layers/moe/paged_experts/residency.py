"""Which expert sits in which GPU slot, and how a step's experts are split into waves.

Pure bookkeeping: no expert moves here. The executor pages ``Wave.loads`` into place before it
runs the wave. With CUDA graphs, decode steps decide on the device (``DeviceResidency``), and
host-planned steps load that state into the policy and store it back.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import AbstractSet, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

# TinyLFU / Dual-EMA frequency-protection constants (shared between host and NPU device).
FREQ_MAX = 15
FREQ_DECAY_INTERVAL = 128
FREQ_EVICT_WEIGHT = 16
PRIOR_INIT_FREQ = 4


def eviction_policy_name() -> str:
    return (
        os.environ.get("SGLANG_PAGED_EXPERTS_EVICTION_POLICY", "lru").strip().lower()
        or "lru"
    )


def use_frequency_protection() -> bool:
    return eviction_policy_name() in ("tinylfu", "freq_lru", "lfu_lru")


class Wave(msgspec.Struct, frozen=True):
    experts: List[int]  # logical expert ids served by this wave
    slots: List[int]  # the GPU slot of each expert, same order
    loads: List[Tuple[int, int]]  # (expert, slot) pairs to page in before the wave runs


class LRUPolicy:
    """Chooses the slot of each expert of a wave, evicting the least recently used experts
    outside it. Slots start holding ``initial_experts`` (default ``0..K-1``)."""

    def __init__(
        self, num_slots: int, initial_experts: Optional[Sequence[int]] = None
    ):
        self.num_slots = num_slots
        experts = (
            list(initial_experts)
            if initial_experts is not None
            else list(range(num_slots))
        )
        if len(experts) != num_slots:
            raise ValueError(
                f"Expected {num_slots} initial experts, got {len(experts)}"
            )
        # Logical expert -> slot for the resident experts, least recently used first.
        self.resident = OrderedDict((int(e), s) for s, e in enumerate(experts))

    def place(self, experts: List[int]) -> Wave:
        """Make ``experts`` (at most ``num_slots``) resident and return where they are."""
        for e in experts:
            if e in self.resident:
                self.resident.move_to_end(e)
        loads = []
        for e in experts:
            if e not in self.resident:
                # Every expert of this wave sits at the LRU tail, so the head is never one of them.
                _, slot = self.resident.popitem(last=False)
                self.resident[e] = slot
                loads.append((e, slot))
        return Wave(
            experts=experts, slots=[self.resident[e] for e in experts], loads=loads
        )


class FrequencyProtectedLRUPolicy(LRUPolicy):
    """TinyLFU / Dual-EMA frequency-protected LRU victim selection.

    Protects frequently activated hot experts from transient cold/prefill bursts by
    scoring candidates by ``effective_age = recency_rank + freq[e] * FREQ_EVICT_WEIGHT``
    with periodic bit-shift aging (halving all frequencies every ``FREQ_DECAY_INTERVAL``
    steps) so stale experts still smoothly age out across domain shifts.
    """

    def __init__(
        self,
        num_slots: int,
        initial_experts: Optional[Sequence[int]] = None,
        prior_seeded: bool = False,
    ):
        super().__init__(num_slots, initial_experts=initial_experts)
        init_f = PRIOR_INIT_FREQ if prior_seeded else 0
        self.slot_freq: Dict[int, int] = {s: init_f for s in range(num_slots)}
        self._step_counter = 0

    def place(self, experts: List[int]) -> Wave:
        self._step_counter += 1
        if (self._step_counter & (FREQ_DECAY_INTERVAL - 1)) == 0:
            for s in self.slot_freq:
                self.slot_freq[s] >>= 1

        protected = set()
        for e in experts:
            if e in self.resident:
                slot = self.resident[e]
                self.resident.move_to_end(e)
                self.slot_freq[slot] = min(FREQ_MAX, self.slot_freq.get(slot, 0) + 1)
                protected.add(e)

        loads = []
        for e in experts:
            if e in self.resident:
                protected.add(e)
                continue
            # Pick lowest effective_age = recency_rank + freq * FREQ_EVICT_WEIGHT
            # among resident experts outside the current wave.
            victim_e = None
            victim_slot = -1
            best_score = None
            for rank, (cand_e, cand_slot) in enumerate(self.resident.items()):
                if cand_e in protected:
                    continue
                score = (
                    rank + self.slot_freq.get(cand_slot, 0) * FREQ_EVICT_WEIGHT,
                    cand_slot,
                )
                if best_score is None or score < best_score:
                    best_score = score
                    victim_e = cand_e
                    victim_slot = cand_slot
            if victim_e is None:
                victim_e, victim_slot = self.resident.popitem(last=False)
            else:
                del self.resident[victim_e]
            self.resident[e] = victim_slot
            self.slot_freq[victim_slot] = 1
            protected.add(e)
            loads.append((e, victim_slot))

        return Wave(
            experts=experts, slots=[self.resident[e] for e in experts], loads=loads
        )


def plan_waves(
    policy: LRUPolicy, distinct: List[int], in_host_rows: AbstractSet[int] = frozenset()
) -> List[Wave]:
    """Split a step's distinct experts into waves of at most ``num_slots`` and place each:
    the resident experts first, then those in host rows (``in_host_rows``, with a store that
    also reads experts from disk), then the rest, so a disk read never evicts a host row a
    later wave of the step still needs.

    A step with no routed expert (all padding) still gets one empty wave, so the layer runs.
    """
    k = policy.num_slots
    ordered = (
        [e for e in distinct if e in policy.resident]
        + [e for e in distinct if e not in policy.resident and e in in_host_rows]
        + [e for e in distinct if e not in policy.resident and e not in in_host_rows]
    )
    groups = [ordered[i : i + k] for i in range(0, len(ordered), k)] or [[]]
    return [policy.place(group) for group in groups]


class DeviceResidency:
    """The LRU (or frequency-protected LRU) residency state on the GPU/NPU, which the decide
    kernel updates in place, plus the buffers of its page-in plan. Slots start holding
    ``initial_experts`` (default ``0..K-1``), like ``LRUPolicy``."""

    def __init__(
        self,
        num_experts: int,
        num_slots: int,
        device,
        initial_experts: Optional[Sequence[int]] = None,
        use_freq: bool = False,
        prior_seeded: bool = False,
    ):
        i32 = dict(dtype=torch.int32, device=device)
        self.step = torch.zeros(1, **i32)
        if initial_experts is not None:
            if len(initial_experts) != num_slots:
                raise ValueError(
                    f"Expected {num_slots} initial experts, got {len(initial_experts)}"
                )
            self.slot_expert = torch.tensor(list(initial_experts), **i32)
            expert_slot_host = [-1] * num_experts
            for s, e in enumerate(initial_experts):
                expert_slot_host[int(e)] = s
            self.expert_slot = torch.tensor(expert_slot_host, **i32)
        else:
            self.slot_expert = torch.arange(num_slots, **i32)
            self.expert_slot = torch.full((num_experts,), -1, **i32)
            self.expert_slot[:num_slots] = self.slot_expert
        self.slot_lastuse = torch.zeros(num_slots, **i32)
        self.use_freq = bool(use_freq)
        init_freq = PRIOR_INIT_FREQ if (self.use_freq and prior_seeded) else 0
        self.slot_freq = torch.full((num_slots,), init_freq, **i32)
        # Device-side cumulative telemetry: [routed_entries, hits, misses, steps]
        self.stats = torch.zeros(4, dtype=torch.int64, device=device)
        self.src = torch.zeros(num_slots, **i32)
        self.dst = torch.zeros(num_slots, **i32)
        self.count = torch.zeros(1, **i32)
        self._step = 0  # the step the last ``load_into`` read
        # An event after a pre-copy into this layer (``precopy``), which its next step waits for.
        self.precopy_join = None

    def decide_args(self, topk, weights, run_ids, run_w):
        """Shared inputs and outputs for standalone and fused device decisions."""
        return (
            topk,
            weights,
            self.step,
            self.slot_expert,
            self.expert_slot,
            self.slot_lastuse,
            self.src,
            self.dst,
            self.count,
            run_ids,
            run_w,
        )

    def load_into(self, policy: LRUPolicy, counts: torch.Tensor) -> List[int]:
        """Make ``policy`` hold this state: the same residents, least recently used first. The
        state is read with ``counts`` (a step's routed entries per expert) in one copy, and
        ``counts`` is returned."""
        k = self.slot_expert.numel()
        if self.use_freq and isinstance(policy, FrequencyProtectedLRUPolicy):
            host = torch.cat(
                [self.slot_expert, self.slot_lastuse, self.slot_freq, self.step, counts]
            ).tolist()
            experts = host[:k]
            lastuse = host[k : 2 * k]
            freqs = host[2 * k : 3 * k]
            self._step = host[3 * k]
            order = sorted(range(k), key=lambda s: (lastuse[s], s))
            policy.resident = OrderedDict((experts[s], s) for s in order)
            policy.slot_freq = {s: freqs[s] for s in range(k)}
            policy._step_counter = self._step
            return host[3 * k + 1 :]
        host = torch.cat(
            [self.slot_expert, self.slot_lastuse, self.step, counts]
        ).tolist()
        experts, lastuse, self._step = host[:k], host[k : 2 * k], host[2 * k]
        order = sorted(range(k), key=lambda s: (lastuse[s], s))
        policy.resident = OrderedDict((experts[s], s) for s in order)
        return host[2 * k + 1 :]

    def store_from(self, policy: LRUPolicy) -> None:
        """Make this state hold ``policy``'s, its recency order as the last steps, in one
        upload that does not wait for the GPU."""
        k, e, base = self.slot_expert.numel(), self.expert_slot.numel(), self._step
        slot_expert, lastuse, expert_slot = [0] * k, [0] * k, [-1] * e
        for rank, (expert, slot) in enumerate(policy.resident.items(), start=1):
            slot_expert[slot] = expert
            lastuse[slot] = base + rank
            expert_slot[expert] = slot
        if self.use_freq and isinstance(policy, FrequencyProtectedLRUPolicy):
            slot_freq = [int(policy.slot_freq.get(s, 0)) for s in range(k)]
            host = torch.tensor(
                slot_expert + lastuse + slot_freq + [base + k] + expert_slot,
                dtype=torch.int32,
            )
            splits = [k, k, k, 1, e]
            states = (
                self.slot_expert,
                self.slot_lastuse,
                self.slot_freq,
                self.step,
                self.expert_slot,
            )
        else:
            host = torch.tensor(
                slot_expert + lastuse + [base + k] + expert_slot, dtype=torch.int32
            )
            splits = [k, k, 1, e]
            states = (self.slot_expert, self.slot_lastuse, self.step, self.expert_slot)
        from sglang.srt.utils.device import is_pin_memory_available

        if is_pin_memory_available(self.step.device):
            host = host.pin_memory()
        host = host.to(self.step.device, non_blocking=True)
        for state, new in zip(states, host.split(splits)):
            state.copy_(new)
