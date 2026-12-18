"""Hierarchical LRU cache of paged MoE experts for one layer.

Three tiers: resident device slots (served by the grouped matmul), staging device slots
(H2D landing pad and prefetch target), and the pinned host store of every expert. All
methods only decide what moves and where; ``transfer.TransferEngine`` moves the bytes.

The device slot count is fixed at construction so the layer's device footprint never
exceeds its configured budget.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Sequence

import msgspec


class OffloadCounters(msgspec.Struct, kw_only=True):
    """Cumulative counters of one layer's cache."""

    demand_hits: int = 0
    demand_staged_hits: int = 0
    demand_misses: int = 0
    useful_prefetches: int = 0
    useless_prefetches: int = 0
    prefetch_pages: int = 0
    demand_h2d_pages: int = 0


class WavePlan(msgspec.Struct, frozen=True, kw_only=True):
    """One wave of experts to run: what is already in place, and what must move."""

    experts: tuple[int, ...]
    hits: tuple[int, ...]
    staged: tuple[int, ...]
    misses: tuple[int, ...]
    evicted: tuple[int, ...]
    # (expert, staging_slot) pages to copy host -> device
    loads: tuple[tuple[int, int], ...]
    # (staging_slot, resident_slot) pages to copy device -> device
    promotions: tuple[tuple[int, int], ...]
    # resident slot of every expert of the wave, in wave order
    slots: tuple[int, ...]


class PrefetchPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Pages admitted into staging slots by the prefetch path."""

    # (expert, staging_slot) pages to copy host -> device
    loads: tuple[tuple[int, int], ...]
    # prefetched experts dropped from staging before they were used
    evicted: tuple[int, ...]


def _dedupe(values: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


class PagedExpertCache:
    """Resident (L1) and staging (L2) slot bookkeeping over one layer's experts (L3)."""

    def __init__(
        self,
        *,
        num_experts: int,
        num_resident: int,
        num_staging: int,
        page_bytes: int,
        budget_bytes: int | None = None,
    ):
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        if num_resident < 1:
            raise ValueError("num_resident must be at least 1")
        if num_staging < 1:
            raise ValueError("num_staging must be at least 1")
        if num_resident > num_experts:
            raise ValueError("num_resident exceeds num_experts")
        self.num_experts = num_experts
        self.num_resident = num_resident
        self.num_staging = num_staging
        self.num_slots = num_resident + num_staging
        self.page_bytes = page_bytes
        self.device_bytes = self.num_slots * page_bytes
        if budget_bytes is not None and self.device_bytes > budget_bytes:
            raise ValueError(
                f"cache needs {self.device_bytes} device bytes, budget is {budget_bytes}"
            )
        # Logical expert -> physical slot; LRU order, least recently used first.
        self.resident: OrderedDict[int, int] = OrderedDict()
        self.staging: OrderedDict[int, int] = OrderedDict()
        self._free_resident = list(range(num_resident - 1, -1, -1))
        self._free_staging = list(
            range(num_resident + num_staging - 1, num_resident - 1, -1)
        )
        # Initially experts 0..K-1 are resident (slots 0..K-1), as without prefetch.
        for expert in range(min(num_resident, num_experts)):
            slot = self._free_resident.pop()
            self.resident[expert] = slot
        self.pinned: set[int] = set()
        self.counters = OffloadCounters()
        self._prefetched: set[int] = set()  # staging entries that came from prefetch
        self._step_protected: set[int] = set()  # warm experts still due in a later wave
        self._step = -1

    # ------------------------------------------------------------------ queries
    @property
    def step(self) -> int:
        return self._step

    def is_resident(self, expert: int) -> bool:
        return expert in self.resident

    def is_staged(self, expert: int) -> bool:
        return expert in self.staging

    def slot_of(self, expert: int) -> int | None:
        slot = self.resident.get(expert)
        return slot

    # ------------------------------------------------------------------ planning
    def plan_step(self, experts: Sequence[int], step: int) -> list[WavePlan]:
        """Plan the transfers that make ``experts`` resident for this step.

        Distinct experts beyond ``num_resident`` are split into waves; experts already in
        the cache go first so the remaining waves do not evict what an earlier wave needs.
        """
        self._step = step
        # Pins protect slots only while one step's waves are planned; transfers and
        # compute of earlier steps are ordered by the transfer engine's events.
        self.pinned.clear()
        distinct = _dedupe(int(e) for e in experts)
        for expert in distinct:
            if not 0 <= expert < self.num_experts:
                raise ValueError(
                    f"expert id {expert} out of range [0, {self.num_experts})"
                )
        # Sort so the wave partition depends only on the routed expert set, not on the
        # cache's resident/staged state; results are then bitwise identical across
        # prefetch policies. Warm pages are protected from eviction until their wave.
        ordered = sorted(distinct)
        self._step_protected = {
            e for e in ordered if e in self.resident or e in self.staging
        }
        # A wave's misses each need a staging slot during the wave, so a wave can never
        # hold more experts than there are staging slots (or resident slots).
        limit = min(self.num_resident, self.num_staging)
        waves = [ordered[i : i + limit] for i in range(0, len(ordered), limit)] or [[]]
        plans: list[WavePlan] = []
        for wave in waves:
            # Waves run one after another, so the previous wave's slots are up for reuse.
            if plans:
                self.finish_wave(plans[-1])
            plans.append(self._plan_wave(wave))
        self._step_protected.clear()
        return plans

    def _plan_wave(self, wave: list[int]) -> WavePlan:
        # Pin the wave first so staging reuse inside the wave cannot drop a staged expert.
        self.pinned.update(wave)
        hits = tuple(e for e in wave if e in self.resident)
        staged = tuple(e for e in wave if e in self.staging)
        misses = tuple(
            e for e in wave if e not in self.resident and e not in self.staging
        )
        for e in hits:
            self.resident.move_to_end(e)

        evicted: list[int] = []
        needed = len(staged) + len(misses)
        while len(self._free_resident) < needed:
            victim = self._resident_victim(hits=hits, staged=staged)
            if victim is None:
                raise RuntimeError(
                    f"no evictable resident expert for wave of {len(wave)} experts "
                    f"(num_resident={self.num_resident}, pinned={len(self.pinned)})"
                )
            slot = self.resident.pop(victim)
            self._free_resident.append(slot)
            evicted.append(victim)

        loads: list[tuple[int, int]] = []
        promotions: list[tuple[int, int]] = []
        slots: list[int] = []
        freed_staging: list[int] = []
        for e in wave:
            if e in staged:
                src_slot = self.staging.pop(e)
                dst_slot = self._free_resident.pop()
                promotions.append((src_slot, dst_slot))
                freed_staging.append(src_slot)
                self.resident[e] = dst_slot
                if e in self._prefetched:
                    self._prefetched.discard(e)
                    self.counters.useful_prefetches += 1
                slots.append(dst_slot)
            elif e in misses:
                src_slot = self._alloc_staging(e)
                # The missed page is promoted in this same wave; keep no staging entry.
                self.staging.pop(e)
                dst_slot = self._free_resident.pop()
                loads.append((e, src_slot))
                promotions.append((src_slot, dst_slot))
                freed_staging.append(src_slot)
                self.resident[e] = dst_slot
                slots.append(dst_slot)
            else:
                self.resident.move_to_end(e)
                slots.append(self.resident[e])
        # Promotion sources become free staging slots, but only for later waves: a copy
        # into a slot freed in this wave would race the d2d copy reading it.
        self._free_staging.extend(freed_staging)
        self._step_protected.difference_update(wave)

        self.counters.demand_hits += len(hits)
        self.counters.demand_staged_hits += len(staged)
        self.counters.demand_misses += len(misses)
        self.counters.demand_h2d_pages += len(misses)
        return WavePlan(
            experts=tuple(wave),
            hits=hits,
            staged=staged,
            misses=misses,
            evicted=tuple(evicted),
            loads=tuple(loads),
            promotions=tuple(promotions),
            slots=tuple(slots),
        )

    def _resident_victim(self, *, hits, staged) -> int | None:
        def protect_filter(expert: int) -> bool:
            return (
                expert not in hits
                and expert not in staged
                and expert not in self.pinned
            )

        victim = next(
            (
                e
                for e in self.resident
                if protect_filter(e) and e not in self._step_protected
            ),
            None,
        )
        if victim is not None:
            return victim
        return next((e for e in self.resident if protect_filter(e)), None)

    def _alloc_staging(self, expert: int) -> int:
        if self._free_staging:
            slot = self._free_staging.pop()
        else:

            def protect_filter(e: int) -> bool:
                return e not in self.pinned and e not in self.resident

            victim = next(
                (
                    e
                    for e in self.staging
                    if protect_filter(e) and e not in self._step_protected
                ),
                None,
            )
            if victim is None:
                victim = next((e for e in self.staging if protect_filter(e)), None)
            if victim is None:
                raise RuntimeError("no free staging slot")
            self._evict_staged(victim)
            slot = self._free_staging.pop()
        self.staging[expert] = slot
        return slot

    def _evict_staged(self, expert: int) -> None:
        slot = self.staging.pop(expert)
        if expert in self._prefetched:
            self._prefetched.discard(expert)
            self.counters.useless_prefetches += 1
        self._free_staging.append(slot)

    def plan_prefetch(self, experts: Iterable[int], max_pages: int) -> PrefetchPlan:
        """Admit up to ``max_pages`` predicted experts into staging slots.

        Never evicts a resident expert, so a wrong prediction cannot disturb what compute
        is about to use; when staging is full, the oldest unused prefetched page makes room.
        """
        loads: list[tuple[int, int]] = []
        evicted: list[int] = []
        for expert in _dedupe(int(e) for e in experts):
            if len(loads) >= max_pages:
                break
            if not 0 <= expert < self.num_experts:
                continue
            if (
                expert in self.resident
                or expert in self.staging
                or expert in self.pinned
            ):
                continue
            if not self._free_staging:
                victim = next((e for e in self.staging if e not in self.pinned), None)
                if victim is None:
                    break
                self._evict_staged(victim)
                evicted.append(victim)
            slot = self._free_staging.pop()
            self.staging[expert] = slot
            self._prefetched.add(expert)
            loads.append((expert, slot))
        self.counters.prefetch_pages += len(loads)
        return PrefetchPlan(loads=tuple(loads), evicted=tuple(evicted))

    def finish_wave(self, wave: WavePlan) -> None:
        """Unpin a wave's experts once its transfers are queued and its compute is enqueued."""
        self.pinned.difference_update(wave.experts)

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict:
        c = self.counters
        demand = c.demand_hits + c.demand_staged_hits + c.demand_misses
        useful = c.useful_prefetches
        useless = c.useless_prefetches
        settled = useful + useless
        return {
            "num_experts": self.num_experts,
            "num_resident": self.num_resident,
            "num_staging": self.num_staging,
            "device_bytes": self.device_bytes,
            "page_bytes": self.page_bytes,
            "demand_pages": demand,
            "demand_hits": c.demand_hits,
            "demand_staged_hits": c.demand_staged_hits,
            "demand_misses": c.demand_misses,
            "cache_hit_rate": (c.demand_hits + c.demand_staged_hits) / demand
            if demand
            else 0.0,
            "prefetch_pages": c.prefetch_pages,
            "useful_prefetches": useful,
            "useless_prefetches": useless,
            "prefetch_accuracy": useful / settled if settled else 0.0,
            "demand_h2d_bytes": c.demand_h2d_pages * self.page_bytes,
            "prefetch_h2d_bytes": c.prefetch_pages * self.page_bytes,
            "d2d_bytes": (c.demand_misses + c.demand_staged_hits) * self.page_bytes,
        }
