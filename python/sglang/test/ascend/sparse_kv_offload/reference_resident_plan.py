"""Independent resident-cache hit/miss/refresh plan oracle for CopySFA tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ResidentRoutePlan:
    source_ids: list[list[int]]
    device_slots: list[list[int]]
    topk_misses: list[int]
    miss_sources: list[int]
    miss_slots: list[int]
    miss_counts: int


class ResidentPlanOracle:
    """CPU equivalent of the LIM resident-cache planning contract."""

    def __init__(self, rows: int, slot_width: int, capacity: int):
        self.capacity = capacity
        self.pools = [
            torch.full((slot_width,), -1, dtype=torch.int32) for _ in range(rows)
        ]

    def apply(
        self,
        row: int,
        selected_sets,
        *,
        length: int,
        cold: bool,
        top_k: int = 2048,
    ) -> ResidentRoutePlan:
        route_sources = [
            sorted({int(source) for source in sources if source >= 0})
            for sources in selected_sets
        ]
        selected = set().union(*route_sources)
        copied = sorted(selected) if cold else []
        if cold:
            for source in range(length):
                if len(copied) == self.capacity:
                    break
                if source not in selected:
                    copied.append(source)
            if len(copied) < self.capacity:
                raise ValueError("cold resident plan cannot fill capacity")
            residents = {source: slot for slot, source in enumerate(copied)}
            route_misses = route_sources
            self.pools[row].fill_(-1)
        else:
            pool = self.pools[row]
            residents = {
                source: slot
                for source, slot in enumerate(pool[:length].tolist())
                if 0 <= slot < self.capacity
            }
            missing = selected.difference(residents)
            copied = sorted(missing)
            victims = [source for source in residents if source not in selected]
            if len(copied) > len(victims):
                raise ValueError("warm resident plan has insufficient victims")
            route_misses = [
                [source for source in sources if source in missing]
                for sources in route_sources
            ]
            for victim, source in zip(victims, copied):
                residents[source] = residents.pop(victim)
                pool[victim] = -1
            copied.extend(
                source
                for source in range(length - len(route_sources), length)
                if source in residents and source not in missing
            )
        copied_slots = [residents[source] for source in copied]
        pool = self.pools[row]
        if copied:
            pool[copied] = torch.tensor(copied_slots, dtype=torch.int32)
        source_ids = []
        device_slots = []
        topk_misses = []
        for sources, misses in zip(route_sources, route_misses):
            miss_set = set(misses)
            ordered = misses + [source for source in sources if source not in miss_set]
            source_ids.append(ordered + [-1] * (top_k - len(ordered)))
            device_slots.append(
                [residents[source] for source in ordered]
                + [-1] * (top_k - len(ordered))
            )
            topk_misses.append(len(misses))
        return ResidentRoutePlan(
            source_ids=source_ids,
            device_slots=device_slots,
            topk_misses=topk_misses,
            miss_sources=copied,
            miss_slots=copied_slots,
            miss_counts=len(copied),
        )
