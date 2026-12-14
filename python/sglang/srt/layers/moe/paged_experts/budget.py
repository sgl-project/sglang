"""Plan a shared expert-cache byte budget for independent devices.

This planning interface does not move experts or change a running executor. A caller
collects a comparable load estimate (e.g. requests/s) and a same-window count per
expert on each device. A slot costs one complete expert page including its paged
tensors. The caller includes staging slots in ``minimum_slots``. The device cap is
available expert-cache memory after reserving space for the model, KV and runtime.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class DeviceBudgetInput:
    page_bytes: int
    capacity_bytes: int
    minimum_slots: int
    load: float
    expert_accesses: Sequence[int]


def plan_device_budgets(
    devices: Mapping[str, DeviceBudgetInput], total_bytes: int
) -> dict[str, int]:
    """Return whole slots per device, within every cap and the shared byte budget.

    After reserving all minima, greedily favor marginal load-weighted access share
    per byte. Frequencies are ranked within each device, hottest first. Ties use the
    device identifier. Leave bytes unused if no additional useful whole page fits.
    """
    if not isinstance(total_bytes, int) or total_bytes < 0:
        raise ValueError("total_bytes must be a nonnegative integer")
    slots, scores = {}, {}
    remaining = total_bytes
    queue = []
    for device, info in devices.items():
        if (
            any(
                type(x) is not int
                for x in (info.page_bytes, info.capacity_bytes, info.minimum_slots)
            )
            or info.page_bytes <= 0
            or info.capacity_bytes < 0
            or info.minimum_slots < 0
            or not math.isfinite(info.load)
            or info.load < 0
            or any(type(n) is not int or n < 0 for n in info.expert_accesses)
        ):
            raise ValueError(f"Invalid cache budget inputs for {device}")
        cap = min(info.capacity_bytes // info.page_bytes, len(info.expert_accesses))
        k = info.minimum_slots
        if k > cap:
            raise ValueError(f"Minimum cache slots exceed capacity on {device}")
        slots[device] = k
        remaining -= k * info.page_bytes
        total = sum(info.expert_accesses)
        ranked = sorted(info.expert_accesses, reverse=True)[:cap]
        scores[device] = [
            (n / total) * info.load / info.page_bytes if total else 0.0 for n in ranked
        ]
        if k < cap and scores[device][k] > 0:
            heapq.heappush(queue, (-scores[device][k], device))
    if remaining < 0:
        raise ValueError("Minimum slots across devices exceed the shared byte budget")
    while queue:
        _, device = heapq.heappop(queue)
        cost = devices[device].page_bytes
        if cost > remaining:
            continue
        remaining -= cost
        slots[device] += 1
        k = slots[device]
        if k < len(scores[device]) and scores[device][k] > 0:
            heapq.heappush(queue, (-scores[device][k], device))
    return slots
