"""Worker placement policies for simulation benchmarks."""

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from sglang_simulator.dataset import GenericRequest


@dataclass
class Worker:
    index: int
    url: str
    active_requests: int = 0


@dataclass(frozen=True)
class SelectionContext:
    request: "GenericRequest"
    prefill_url: str | None = None


class Policy(Protocol):
    """The simulator uses sgl-router's select(workers, ctx) contract for both roles."""

    def select(self, workers: Sequence[Worker], ctx: SelectionContext) -> Worker | None:
        """Choose from this role's candidates, returning None for an empty pool."""
        ...


class RoundRobinPolicy:
    def __init__(self):
        self._counter = 0

    def select(self, workers: Sequence[Worker], ctx: SelectionContext) -> Worker | None:
        if not workers:
            return None
        worker = workers[self._counter % len(workers)]
        self._counter += 1
        return worker


class PowerOfTwoChoicesPolicy:
    def select(self, workers: Sequence[Worker], ctx: SelectionContext) -> Worker | None:
        if not workers:
            return None
        if len(workers) == 1:
            return workers[0]
        first, second = random.sample(workers, 2)
        return first if first.active_requests <= second.active_requests else second


ROUTING_POLICIES: dict[str, type[Policy]] = {
    "round_robin": RoundRobinPolicy,
    "power_of_two": PowerOfTwoChoicesPolicy,
}
