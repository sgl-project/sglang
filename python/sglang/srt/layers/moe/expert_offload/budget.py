"""Device-memory budget policies for the expert offload caches.

A policy decides how many resident expert pages each MoE layer of one device may hold
inside a hard byte budget. The default is an equal share per layer; ``HeatWeightedBudget``
shifts pages between layers by how often their experts are used.

``MultiDeviceCoordinator`` is the extension point for coordinating budgets across several
devices: it takes each device's per-layer expert heat and current device load, asks the
policy for a per-device budget, and hands the result to the registered callbacks. The
default policy is static (computed once at start-up); dynamic rebalancing is opt-in.
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional, Protocol, Sequence

import msgspec


class BudgetRequest(msgspec.Struct, frozen=True, kw_only=True):
    """Everything a policy needs to size one device's resident pages."""

    device: int
    num_layers: int
    page_bytes: int
    num_staging: int
    total_budget_bytes: int
    min_resident: int
    layer_heat: tuple[float, ...] = ()
    device_load: float = 0.0


class DeviceBudgetPolicy(Protocol):
    """Sizes the resident pages of each layer on one device."""

    def allocate(self, request: BudgetRequest) -> tuple[int, ...]:
        """Return the resident slot count of every layer, in layer order."""
        ...


class EqualShareBudget:
    """Every layer gets the same number of resident slots, as many as the budget allows."""

    def allocate(self, request: BudgetRequest) -> tuple[int, ...]:
        budget = _resident_capacity(request)
        if budget < request.min_resident * request.num_layers:
            raise ValueError(
                f"budget {request.total_budget_bytes} bytes fits {budget} resident slots, "
                f"needs at least {request.min_resident} per layer for {request.num_layers} "
                "layers"
            )
        per_layer = budget // request.num_layers
        return (per_layer,) * request.num_layers


class HeatWeightedBudget:
    """Equal share, then pages moved from cold layers to hot ones by expert heat."""

    def allocate(self, request: BudgetRequest) -> tuple[int, ...]:
        base = EqualShareBudget().allocate(request)
        capacity = _resident_capacity(request)
        spare = capacity - sum(base)
        heat = request.layer_heat
        if spare <= 0 or len(heat) != request.num_layers:
            return base
        total = sum(max(h, 0.0) for h in heat)
        if total <= 0.0:
            return base
        extra = [int(spare * max(h, 0.0) / total) for h in heat]
        result = [b + e for b, e in zip(base, extra)]
        # Hand out the rounding remainder to the hottest layers.
        order = sorted(range(request.num_layers), key=lambda i: heat[i], reverse=True)
        for i in order[: spare - sum(extra)]:
            result[i] += 1
        return tuple(result)


def _resident_capacity(request: BudgetRequest) -> int:
    """Total resident slots across all layers that fit the budget next to the staging slots."""
    total_pages = request.total_budget_bytes // request.page_bytes
    return total_pages - request.num_staging * request.num_layers


class MultiDeviceCoordinator:
    """Applies a ``DeviceBudgetPolicy`` across devices and delivers per-layer slot budgets.

    Callbacks are registered per device with ``register``; ``rebalance`` recomputes the
    per-layer resident counts from each device's layer heat and load and invokes the callbacks
    of the devices whose allocation changed. A callback receives ``(layer_id, num_resident)``;
    changing slots of a materialized layer is an implementation concern of the callback, so a
    deployment that only sizes layers at start-up registers a callback that records the value.
    """

    def __init__(self, policy: Optional[DeviceBudgetPolicy] = None):
        self._policy = policy if policy is not None else EqualShareBudget()
        self._callbacks: dict[int, Callable[[int, int], None]] = {}
        self._last: dict[int, tuple[int, ...]] = {}

    def register(self, device: int, callback: Callable[[int, int], None]) -> None:
        self._callbacks[device] = callback

    def allocate(self, request: BudgetRequest) -> tuple[int, ...]:
        slots = self._policy.allocate(request)
        self._deliver(request.device, slots)
        return slots

    def rebalance(
        self,
        requests: Sequence[BudgetRequest],
        heat_by_device: Optional[Mapping[int, Sequence[float]]] = None,
        load_by_device: Optional[Mapping[int, float]] = None,
    ) -> dict[int, tuple[int, ...]]:
        """Re-size every device; heat and load may be passed separately from the requests."""
        result: dict[int, tuple[int, ...]] = {}
        for request in requests:
            heat = (
                tuple(heat_by_device.get(request.device, ()))
                if heat_by_device is not None
                else request.layer_heat
            )
            load = (
                load_by_device.get(request.device, 0.0)
                if load_by_device is not None
                else request.device_load
            )
            sized = msgspec.structs.replace(request, layer_heat=heat, device_load=load)
            slots = self._policy.allocate(sized)
            self._deliver(request.device, slots)
            result[request.device] = slots
        return result

    def _deliver(self, device: int, slots: tuple[int, ...]) -> None:
        if self._last.get(device) == slots:
            return
        self._last[device] = slots
        callback = self._callbacks.get(device)
        if callback is None:
            return
        for layer_id, num_resident in enumerate(slots):
            callback(layer_id, num_resident)
