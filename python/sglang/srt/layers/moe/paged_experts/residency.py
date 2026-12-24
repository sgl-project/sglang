"""Which expert sits in which GPU slot, and how a step's experts are split into waves.

Pure bookkeeping: no expert moves here. The executor pages ``Wave.loads`` into place before it
runs the wave. With CUDA graphs, decode steps decide on the device (``DeviceResidency``), and
host-planned steps load that state into the policy and store it back.
"""

from __future__ import annotations

import math
import struct
from collections import OrderedDict
from typing import AbstractSet, List, Optional, Tuple, Union

import msgspec
import torch

DEFAULT_DECAY_HALF_LIFE = 16.0
VALID_REPLACEMENT_POLICIES = ("lru", "decayed_lfu")
# Rebase the log2 priority epoch once (step - base) / half_life reaches this threshold so
# float32 priorities keep >=14 bits of fractional precision (<= 2^-14 ULP) indefinitely.
PRIORITY_REBASE_LOG2 = 512.0
# Below this difference, 2**(-diff) < 2**-25 (below float32 machine epsilon).
_LOG2_ADD_CUTOFF = 25.0
# Floor after rebases / cold pre-copy insertion; strictly below any live priority.
MIN_PRIORITY = -1e6
# Renormalize int32 step / priority_base counters before approaching INT32_MAX (2^31 - 1),
# preventing signed int32 overflow in both DeviceResidency.store_from and GPU decide kernels.
STEP_RENORM_THRESHOLD = 1 << 30


def _f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 to match GPU ``float`` semantics."""
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _log2_add_one(priority: float, u: float) -> float:
    """Numerically stable IEEE-754 float32 ``log2(2**priority + 2**u)`` without overflow.

    Computes in float32 to match ``paged_experts_decide_kernel`` and ``DeviceResidency.slot_priority``
    so host/device handoffs never introduce FP64-vs-FP32 tie-breaking divergence.
    """
    p = _f32(priority)
    u32 = _f32(u)
    hi = p if p >= u32 else u32
    diff = _f32(abs(_f32(p - u32)))
    if diff >= _LOG2_ADD_CUTOFF:
        return hi
    add = _f32(math.log2(_f32(1.0 + _f32(math.pow(2.0, -diff)))))
    return _f32(hi + add)


def _int32_to_float32(bits: int) -> float:
    return struct.unpack("=f", struct.pack("=i", bits))[0]


def validate_replacement_policy(policy: str) -> str:
    """Validate a paged-experts replacement policy name."""
    if policy not in VALID_REPLACEMENT_POLICIES:
        raise ValueError(
            f"Unknown paged experts replacement policy: {policy!r}. "
            f"Expected one of {VALID_REPLACEMENT_POLICIES}."
        )
    return policy


# Smallest positive normal float32 reciprocal (FLT_MIN); below this FTZ flushes decay to 0.
MIN_INV_HALF_LIFE_F32 = 2.0**-126


def validate_decay_half_life(half_life: float) -> float:
    """Validate that ``half_life`` has a float32 reciprocal in ``[FLT_MIN, PRIORITY_REBASE_LOG2)``.

    Requiring ``1 / half_life < PRIORITY_REBASE_LOG2`` (i.e. ``half_life > 1 / 512``) ensures:
    - a single forward step cannot immediately trigger an epoch rebase,
    - ``float32(int64(now) - int64(base)) * inv_half_life`` cannot overflow ``float32`` for any
      ``int32`` step delta (``2^32 * 512 = 2^41 << FLT_MAX``), and
    - sequential rebase shifts stay bounded (``< 2 * PRIORITY_REBASE_LOG2``) rather than clamping
      all prior slot priorities to ``MIN_PRIORITY``.
    """
    if isinstance(half_life, bool) or not isinstance(half_life, (int, float)):
        raise ValueError(
            f"decay_half_life must be a finite number greater than 0, got {half_life!r}"
        )
    hl = float(half_life)
    if not (0.0 < hl < float("inf")):
        raise ValueError(
            f"decay_half_life must be finite and greater than 0, got {half_life}"
        )
    try:
        inv_f32 = struct.unpack("=f", struct.pack("=f", 1.0 / hl))[0]
    except OverflowError as exc:
        raise ValueError(
            f"decay_half_life ({half_life}) reciprocal overflows float32"
        ) from exc
    if not (MIN_INV_HALF_LIFE_F32 <= inv_f32 < PRIORITY_REBASE_LOG2):
        raise ValueError(
            f"decay_half_life ({half_life}) must have a positive normal float32 reciprocal "
            f"strictly below {PRIORITY_REBASE_LOG2} (i.e. half_life > 1/{int(PRIORITY_REBASE_LOG2)})"
        )
    return hl


class Wave(msgspec.Struct, frozen=True):
    experts: List[int]  # logical expert ids served by this wave
    slots: List[int]  # the GPU slot of each expert, same order
    loads: List[Tuple[int, int]]  # (expert, slot) pairs to page in before the wave runs


class LRUPolicy:
    """Chooses the slot of each expert of a wave, evicting the least recently used experts
    outside it. Slots start holding experts 0..K-1."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        # Logical expert -> slot for the resident experts, least recently used first.
        self.resident = OrderedDict((e, e) for e in range(num_slots))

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


class DecayedLFUPolicy:
    """Chooses the slot of each expert of a wave using exponentially decayed frequency.

    Each slot holds one log2-scaled priority ``log2(decayed_count) + (step - base) / half_life``.
    Because untouched slots decay uniformly with ``step``, no per-step decay pass is needed, and
    the relative priority order matches the true decayed frequency exactly. Every distinct expert
    used in a step adds 1 to its decayed count; a missing expert evicts the lowest-priority slot
    unused in this wave (lowest slot index on ties) and enters with frequency 1.
    Initial residents start at ``step=0`` with priority ``0.0`` and ``place(..., advance_step=True)``
    advances the clock before scoring (so the first access runs at ``step=1`` and ranks above an
    untouched initial resident; note that ``aeilot/expert-aware-batching``'s offline fastsim scores
    the first access at ``step=0``).

    CPU/GPU precision contract:
    Both ``DecayedLFUPolicy`` (CPU) and ``paged_experts_decide_kernel`` (GPU) store and update
    log2 priorities in IEEE-754 ``float32`` with identical epoch rebasing (``PRIORITY_REBASE_LOG2``)
    and int32 clock renormalization (``STEP_RENORM_THRESHOLD``). Host-device handoffs via
    ``DeviceResidency.store_from`` / ``load_into`` are therefore bit-exact. Residual libm vs CUDA
    ``log2f``/``exp2f`` differences are at most 1-2 ULP on the log-sum-exp delta term and only
    affect tie-breaking between slots whose decayed frequencies already agree to ``< 1e-6``
    relative error (affecting residency slot choice only, never MoE output values).

    Recommended ``half_life`` range is ``8``-``32`` steps (default ``16.0``); half-lives
    ``>= 64`` steps (and plain LFU) can retain stale experts and regress significantly vs LRU
    at large cache sizes ``K``.
    """

    def __init__(
        self,
        num_slots: int,
        *,
        half_life: float = DEFAULT_DECAY_HALF_LIFE,
    ):
        self.num_slots = num_slots
        self.half_life = validate_decay_half_life(half_life)
        self._inv_half_life = _f32(1.0 / self.half_life)
        self._step = 0
        self._priority_base = 0
        self._slot_expert = list(range(num_slots))
        self._slot_lastuse = [0] * num_slots
        self._slot_priority = [0.0] * num_slots
        self.resident: OrderedDict[int, int] = OrderedDict()
        self._rebuild_resident()

    @property
    def step(self) -> int:
        return self._step

    @property
    def priority_base(self) -> int:
        return self._priority_base

    @property
    def slot_expert(self) -> List[int]:
        return list(self._slot_expert)

    @property
    def slot_lastuse(self) -> List[int]:
        return list(self._slot_lastuse)

    @property
    def slot_priority(self) -> List[float]:
        return list(self._slot_priority)

    def _rebuild_resident(self) -> None:
        order = sorted(range(self.num_slots), key=lambda s: (self._slot_priority[s], s))
        self.resident = OrderedDict((self._slot_expert[s], s) for s in order)

    def load_state(
        self,
        *,
        slot_expert: List[int],
        slot_lastuse: List[int],
        slot_priority: List[float],
        step: int,
        priority_base: int,
    ) -> None:
        self._slot_expert = list(slot_expert)
        self._slot_lastuse = list(slot_lastuse)
        self._slot_priority = [_f32(p) for p in slot_priority]
        self._step = int(step)
        self._priority_base = int(priority_base)
        self._rebuild_resident()

    def _advance_step(self) -> float:
        next_step = self._step + 1
        u = _f32(_f32(float(next_step - self._priority_base)) * self._inv_half_life)
        if next_step >= STEP_RENORM_THRESHOLD:
            # Renormalize int32 step/priority_base before approaching INT32_MAX while
            # preserving exact relative log2 decayed priorities.
            if u > 0.0:
                min_p = _f32(MIN_PRIORITY)
                self._slot_priority = [
                    max(_f32(p - u), min_p) for p in self._slot_priority
                ]
            self._step = 1
            self._priority_base = 1
            self._slot_lastuse = [0] * self.num_slots
            return 0.0
        self._step = next_step
        if u >= _f32(PRIORITY_REBASE_LOG2):
            shift = u
            min_p = _f32(MIN_PRIORITY)
            self._slot_priority = [
                max(_f32(p - shift), min_p) for p in self._slot_priority
            ]
            self._priority_base = self._step
            u = 0.0
        return u

    def place(self, experts: List[int], *, advance_step: bool = True) -> Wave:
        """Make ``experts`` (at most ``num_slots``) resident and return where they are."""
        if advance_step:
            u = self._advance_step()
        else:
            u = _f32(
                _f32(float(self._step - self._priority_base)) * self._inv_half_life
            )
        now = self._step

        distinct = list(dict.fromkeys(experts))
        busy = set()
        for e in distinct:
            slot = self.resident.get(e)
            if slot is not None:
                busy.add(slot)
                self._slot_lastuse[slot] = now
                self._slot_priority[slot] = _log2_add_one(self._slot_priority[slot], u)

        loads = []
        for e in distinct:
            if e in self.resident:
                continue
            victim = min(
                (s for s in range(self.num_slots) if s not in busy),
                key=lambda s: (self._slot_priority[s], s),
            )
            old = self._slot_expert[victim]
            if old in self.resident and self.resident[old] == victim:
                del self.resident[old]
            self._slot_expert[victim] = e
            self._slot_lastuse[victim] = now
            self._slot_priority[victim] = u
            self.resident[e] = victim
            busy.add(victim)
            loads.append((e, victim))

        self._rebuild_resident()
        return Wave(
            experts=experts, slots=[self.resident[e] for e in experts], loads=loads
        )


ResidencyPolicy = Union[LRUPolicy, DecayedLFUPolicy]


def make_policy(
    num_slots: int,
    *,
    replacement_policy: str = "lru",
    decay_half_life: float = DEFAULT_DECAY_HALF_LIFE,
) -> ResidencyPolicy:
    """Build the host residency policy for ``replacement_policy``."""
    validate_replacement_policy(replacement_policy)
    if replacement_policy == "lru":
        return LRUPolicy(num_slots)
    return DecayedLFUPolicy(num_slots, half_life=decay_half_life)


def plan_waves(
    policy: ResidencyPolicy,
    distinct: List[int],
    in_host_rows: AbstractSet[int] = frozenset(),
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
    if isinstance(policy, DecayedLFUPolicy):
        # All waves belong to one forward step: advance the decay clock once on the first wave.
        return [
            policy.place(group, advance_step=(idx == 0))
            for idx, group in enumerate(groups)
        ]
    return [policy.place(group) for group in groups]


class DeviceResidency:
    """The residency state on the GPU, which the decide kernel updates in place, plus the
    buffers of its page-in plan. Slots start holding experts 0..K-1, like ``LRUPolicy``."""

    def __init__(
        self,
        num_experts: int,
        num_slots: int,
        device,
        *,
        replacement_policy: str = "lru",
        decay_half_life: float = DEFAULT_DECAY_HALF_LIFE,
    ):
        self.replacement_policy = validate_replacement_policy(replacement_policy)
        self.decay_half_life = validate_decay_half_life(decay_half_life)
        i32 = dict(dtype=torch.int32, device=device)
        self.step = torch.zeros(1, **i32)
        self.slot_expert = torch.arange(num_slots, **i32)
        self.expert_slot = torch.full((num_experts,), -1, **i32)
        self.expert_slot[:num_slots] = self.slot_expert
        self.slot_lastuse = torch.zeros(num_slots, **i32)
        self.slot_priority: Optional[torch.Tensor] = (
            torch.zeros(num_slots, dtype=torch.float32, device=device)
            if replacement_policy == "decayed_lfu"
            else None
        )
        self.priority_base: Optional[torch.Tensor] = (
            torch.zeros(1, **i32) if replacement_policy == "decayed_lfu" else None
        )
        self.src = torch.zeros(num_slots, **i32)
        self.dst = torch.zeros(num_slots, **i32)
        self.count = torch.zeros(1, **i32)
        self._step = 0  # the step the last ``load_into`` read
        self._priority_base = 0
        # An event after a pre-copy into this layer (``precopy``), which its next step waits for.
        self.precopy_join = None

    @property
    def is_decayed_lfu(self) -> bool:
        return self.replacement_policy == "decayed_lfu"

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

    def load_into(self, policy: ResidencyPolicy, counts: torch.Tensor) -> List[int]:
        """Make ``policy`` hold this state. The state is read with ``counts`` (a step's routed
        entries per expert) in one copy, and ``counts`` is returned."""
        k = self.slot_expert.numel()
        if isinstance(policy, DecayedLFUPolicy):
            assert self.slot_priority is not None and self.priority_base is not None
            # Pack float32 priorities as int32 bits so the entire state + counts transfer in one sync.
            host = torch.cat(
                [
                    self.slot_expert,
                    self.slot_lastuse,
                    self.slot_priority.view(torch.int32),
                    self.step,
                    self.priority_base,
                    counts,
                ]
            ).tolist()
            experts = host[:k]
            lastuse = host[k : 2 * k]
            priorities = [_int32_to_float32(bits) for bits in host[2 * k : 3 * k]]
            self._step = host[3 * k]
            self._priority_base = host[3 * k + 1]
            policy.load_state(
                slot_expert=experts,
                slot_lastuse=lastuse,
                slot_priority=priorities,
                step=self._step,
                priority_base=self._priority_base,
            )
            return host[3 * k + 2 :]

        host = torch.cat(
            [self.slot_expert, self.slot_lastuse, self.step, counts]
        ).tolist()
        experts, lastuse, self._step = host[:k], host[k : 2 * k], host[2 * k]
        order = sorted(range(k), key=lambda s: (lastuse[s], s))
        policy.resident = OrderedDict((experts[s], s) for s in order)
        return host[2 * k + 1 :]

    def store_from(self, policy: ResidencyPolicy) -> None:
        """Make this state hold ``policy``'s without waiting for the GPU."""
        k, e = self.slot_expert.numel(), self.expert_slot.numel()
        if isinstance(policy, DecayedLFUPolicy):
            assert self.slot_priority is not None and self.priority_base is not None
            slot_expert = policy.slot_expert
            slot_lastuse = policy.slot_lastuse
            slot_priority = policy.slot_priority
            expert_slot = [-1] * e
            for slot, expert in enumerate(slot_expert):
                if 0 <= expert < e:
                    expert_slot[expert] = slot
            self._step = policy.step
            self._priority_base = policy.priority_base
            host_i32 = torch.tensor(
                slot_expert
                + slot_lastuse
                + [policy.step, policy.priority_base]
                + expert_slot,
                dtype=torch.int32,
            )
            host_f32 = torch.tensor(slot_priority, dtype=torch.float32)
            from sglang.srt.utils.device import is_pin_memory_available

            if is_pin_memory_available(self.step.device):
                host_i32 = host_i32.pin_memory()
                host_f32 = host_f32.pin_memory()
            host_i32 = host_i32.to(self.step.device, non_blocking=True)
            host_f32 = host_f32.to(self.step.device, non_blocking=True)
            states = (
                self.slot_expert,
                self.slot_lastuse,
                self.step,
                self.priority_base,
                self.expert_slot,
            )
            for state, new in zip(states, host_i32.split([k, k, 1, 1, e])):
                state.copy_(new)
            self.slot_priority.copy_(host_f32)
            return

        base = self._step
        if base < 0 or base + k >= STEP_RENORM_THRESHOLD:
            base = 0
            self._step = 0
        slot_expert, lastuse, expert_slot = [0] * k, [0] * k, [-1] * e
        for rank, (expert, slot) in enumerate(policy.resident.items(), start=1):
            slot_expert[slot] = expert
            lastuse[slot] = base + rank
            expert_slot[expert] = slot
        host = torch.tensor(
            slot_expert + lastuse + [base + k] + expert_slot, dtype=torch.int32
        )
        from sglang.srt.utils.device import is_pin_memory_available

        if is_pin_memory_available(self.step.device):
            host = host.pin_memory()
        host = host.to(self.step.device, non_blocking=True)
        states = (self.slot_expert, self.slot_lastuse, self.step, self.expert_slot)
        for state, new in zip(states, host.split([k, k, 1, e])):
            state.copy_(new)
