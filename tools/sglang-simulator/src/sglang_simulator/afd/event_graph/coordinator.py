"""Pure integer-nanosecond DAG scheduling; no runtime or model integration.

Resource IDs are hashable, unit-capacity tokens shared across all actors/domains.
Callers supply stream dependencies explicitly; drain() schedules all ready events
by (earliest_start_ns, event_id) and raises DeadlockError on cycles or unresolved
events.
"""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush


class DeadlockError(RuntimeError):
    """Unscheduled events or dependency cycles in ``wait_graph``."""

    def __init__(self, wait_graph):
        self.wait_graph = wait_graph
        super().__init__(f"Unresolved event wait graph: {wait_graph!r}")


@dataclass(frozen=True)
class ExecutionTrace:
    events: list[dict]
    total_devices: int
    request_placement: list[dict] | None = None
    source_control: str = "virtual_afd_event_model"


class EventCoordinator:
    def __init__(self):
        self._events: list[dict] = []
        self._timed_events: list[int] = []

    def _event(self, event_id):
        if type(event_id) is not int or not 0 <= event_id < len(self._events):
            raise ValueError(f"Missing event/dependency: {event_id!r}")
        return self._events[event_id]

    def _validate(self, duration_ns, deps, resources):
        if type(duration_ns) is not int or duration_ns < 0:
            raise ValueError("duration_ns must be a non-negative integer")
        deps = tuple(deps)
        for dep in deps:
            self._event(dep)
        return tuple(dict.fromkeys(deps)), tuple(dict.fromkeys(resources))

    def _invalidate(self):
        for event_id in self._timed_events:
            event = self._events[event_id]
            event["start_ns"] = event["finish_ns"] = None
        self._timed_events.clear()

    def reserve(self, actor, kind, domain="", metadata=None):
        event_id = len(self._events)
        self._events.append(
            dict(
                id=event_id,
                actor=actor,
                kind=kind,
                domain=domain,
                metadata=dict(metadata or {}),
                deps=(),
                resources=(),
                duration=None,
                start_ns=None,
                finish_ns=None,
            )
        )
        self._invalidate()
        return event_id

    def submit(
        self, actor, kind, duration_ns, resources=(), deps=(), metadata=None, domain=""
    ):
        deps, resources = self._validate(duration_ns, deps, resources)
        event_id = self.reserve(actor, kind, domain, metadata)
        self.resolve(event_id, deps, duration_ns, resources)
        return event_id

    def resolve(self, event_id, deps=(), duration_ns=0, resources=()):
        event = self._event(event_id)
        if event["duration"] is not None:
            raise ValueError(f"Event {event_id} already resolved")
        deps, resources = self._validate(duration_ns, deps, resources)
        event.update(deps=deps, duration=duration_ns, resources=resources)
        self._invalidate()

    def drain(self):
        """Schedule all possible events; raise DeadlockError with remaining wait graph."""
        self._invalidate()
        available = {}
        dependents = [[] for _ in self._events]
        remaining = [len(event["deps"]) for event in self._events]
        dependency_finish = [0] * len(self._events)
        ready = []
        for event in self._events:
            for dep in event["deps"]:
                dependents[dep].append(event["id"])
            if not event["deps"] and event["duration"] is not None:
                ready.append((0, event["id"]))
        heapify(ready)
        while ready:
            earliest, event_id = heappop(ready)
            event = self._events[event_id]
            start = max(
                earliest,
                max((available.get(r, 0) for r in event["resources"]), default=0),
            )
            # Availability only increases: queued times are lower bounds. Requeue a
            # stale candidate until its full (start, id) key beats all lower bounds.
            if ready and (start, event_id) > ready[0]:
                heappush(ready, (start, event_id))
                continue
            finish = start + event["duration"]
            event.update(start_ns=start, finish_ns=finish)
            self._timed_events.append(event_id)
            for resource in event["resources"]:
                available[resource] = finish
            for dependent in dependents[event_id]:
                remaining[dependent] -= 1
                dependency_finish[dependent] = max(dependency_finish[dependent], finish)
                if (
                    remaining[dependent] == 0
                    and self._events[dependent]["duration"] is not None
                ):
                    heappush(ready, (dependency_finish[dependent], dependent))
        if len(self._timed_events) != len(self._events):
            raise DeadlockError(
                {
                    i: dict(
                        deps=[
                            d
                            for d in event["deps"]
                            if self._events[d]["finish_ns"] is None
                        ],
                        unresolved=event["duration"] is None,
                        actor=event["actor"],
                        kind=event["kind"],
                        domain=event["domain"],
                        metadata=dict(event["metadata"]),
                    )
                    for i, event in enumerate(self._events)
                    if event["finish_ns"] is None
                }
            )

    def finish(self, event_id):
        self._event(event_id)
        self.drain()
        return self._events[event_id]["finish_ns"]

    def export(self):
        """Return detached records; times are None until drain (or after edits)."""
        return [
            dict(
                e,
                deps=list(e["deps"]),
                resources=list(e["resources"]),
                metadata=dict(e["metadata"]),
            )
            for e in self._events
        ]

    @property
    def events(self):
        return self.export()
