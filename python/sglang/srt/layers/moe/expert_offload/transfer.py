"""Asynchronous expert page transfers on dedicated streams, and their synchronization.

Two streams per layer: ``h2d`` (pinned host -> staging slot) and ``d2d`` (staging slot ->
resident slot). Each physical device slot carries the event of the last stream that wrote or
read it; a stream that overwrites a slot first waits on that event, and the compute stream
waits on the event of every slot it is about to read. Events are pooled per slot and only
reused after ``query()`` reports completion, so an in-flight event is never overwritten.
No method synchronizes the device except the sampled wait measurement.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import msgspec
import torch


class TransferCounters(msgspec.Struct, kw_only=True):
    h2d_pages: int = 0
    h2d_bytes: int = 0
    d2d_pages: int = 0
    d2d_bytes: int = 0
    wait_calls: int = 0
    sampled_waits: int = 0
    exposed_wait_ms: float = 0.0
    max_exposed_wait_ms: float = 0.0


class _ActiveEvent(msgspec.Struct, kw_only=True):
    event: object
    # True when a transfer stream wrote the slot; False when compute last read it.
    from_transfer: bool


class NpuStreamApi:
    """Thin wrapper over torch.npu streams/events so tests can inject a fake."""

    def __init__(self, device: Optional[object] = None):
        self._device = device

    def _npu(self):
        return torch.npu

    def current_stream(self):
        return self._npu().current_stream()

    def new_stream(self):
        if self._device is None:
            return self._npu().Stream()
        return self._npu().Stream(device=self._device)

    def new_event(self, *, timing: bool = False):
        return self._npu().Event(enable_timing=timing)

    def stream_scope(self, stream):
        return self._npu().stream(stream)

    def copy_many(self, pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
        torch._foreach_copy_(
            [dst for dst, _ in pairs], [src for _, src in pairs], non_blocking=True
        )


class TransferEngine:
    """Moves expert pages of one layer between its host store and device slot tables."""

    def __init__(
        self,
        *,
        host_tables: dict[str, torch.Tensor],
        device_tables: dict[str, torch.Tensor],
        api: Optional[object] = None,
        wait_sample: int = 64,
    ):
        if not host_tables or set(host_tables) != set(device_tables):
            raise ValueError("host and device tables must be non-empty and named alike")
        self._host = host_tables
        self._device = device_tables
        self.page_bytes = sum(
            table[0].numel() * table.element_size() for table in host_tables.values()
        )
        self.num_slots = next(iter(device_tables.values())).shape[0]
        self._api = api if api is not None else NpuStreamApi()
        self._wait_sample = max(int(wait_sample), 1)
        self._h2d_stream = None
        self._d2d_stream = None
        self._slot_event_pool: dict[int, list] = {}
        self._compute_event_pool: list = []
        self._active: dict[int, _ActiveEvent] = {}
        # Timing pair of the last sampled wait, read once it has completed.
        self._pending_wait_timing: Optional[tuple[object, object]] = None
        self.counters = TransferCounters()
        self._closed = False

    # ------------------------------------------------------------------ streams
    def _streams(self):
        if self._h2d_stream is None:
            self._h2d_stream = self._api.new_stream()
            self._d2d_stream = self._api.new_stream()
        return self._h2d_stream, self._d2d_stream

    def ensure_streams(self) -> None:
        """Create the two transfer streams eagerly (once)."""
        self._streams()

    # ------------------------------------------------------------------ transfers
    def h2d_async(self, loads: Sequence[tuple[int, int]]) -> None:
        """Copy host expert rows to staging slots: ``loads`` is ``(expert, slot)`` pairs."""
        if not loads:
            return
        h2d_stream, _ = self._streams()
        for _, slot in loads:
            self._order_write(h2d_stream, slot)
        with self._api.stream_scope(h2d_stream):
            self._api.copy_many(
                [
                    (self._device[name][slot], host[expert])
                    for expert, slot in loads
                    for name, host in self._host.items()
                ]
            )
        self._mark_transfer_written(h2d_stream, [slot for _, slot in loads])
        pages = len(loads)
        self.counters.h2d_pages += pages
        self.counters.h2d_bytes += pages * self.page_bytes

    def d2d_async(self, promotions: Sequence[tuple[int, int]]) -> None:
        """Copy staged pages to resident slots: ``promotions`` is ``(src, dst)`` slot pairs."""
        if not promotions:
            return
        _, d2d_stream = self._streams()
        for src, dst in promotions:
            self._order_write(d2d_stream, src)
            self._order_write(d2d_stream, dst)
        with self._api.stream_scope(d2d_stream):
            self._api.copy_many(
                [
                    (device[dst], device[src])
                    for src, dst in promotions
                    for device in self._device.values()
                ]
            )
        slots: list[int] = []
        for src, dst in promotions:
            slots.append(src)
            slots.append(dst)
        self._mark_transfer_written(d2d_stream, slots)
        pages = len(promotions)
        self.counters.d2d_pages += pages
        self.counters.d2d_bytes += pages * self.page_bytes

    # ------------------------------------------------------------------ sync
    def wait_compute(self, slots: Iterable[int], compute_stream=None) -> None:
        """Order the compute stream after the pending transfer writes of ``slots``."""
        compute = (
            compute_stream if compute_stream is not None else self._api.current_stream()
        )
        pending = [
            self._active[slot]
            for slot in slots
            if slot in self._active and self._active[slot].from_transfer
        ]
        self.counters.wait_calls += 1
        if not pending:
            return
        self._drain_wait_timing()
        sample = (
            self.counters.wait_calls % self._wait_sample == 0
            and self._pending_wait_timing is None
        )
        t0 = None
        if sample:
            t0 = self._api.new_event(timing=True)
            t0.record(compute)
        for state in pending:
            compute.wait_event(state.event)
        if sample:
            t1 = self._api.new_event(timing=True)
            t1.record(compute)
            # Read on a later wait once the event has completed; never synchronize here.
            self._pending_wait_timing = (t0, t1)

    def _drain_wait_timing(self) -> None:
        pending = self._pending_wait_timing
        if pending is None:
            return
        t0, t1 = pending
        if not t1.query():
            return
        self._pending_wait_timing = None
        elapsed = float(t0.elapsed_time(t1))
        self.counters.sampled_waits += 1
        self.counters.exposed_wait_ms += elapsed
        self.counters.max_exposed_wait_ms = max(
            self.counters.max_exposed_wait_ms, elapsed
        )

    def mark_compute_done(self, slots: Iterable[int], compute_stream=None) -> None:
        """Record that compute has read ``slots``; a later write to them waits on this."""
        compute = (
            compute_stream if compute_stream is not None else self._api.current_stream()
        )
        event = self._acquire_compute_event()
        event.record(compute)
        for slot in slots:
            self._active[slot] = _ActiveEvent(event=event, from_transfer=False)

    # ------------------------------------------------------------------ events
    def _order_write(self, stream, slot: int) -> None:
        state = self._active.get(slot)
        if state is None:
            return
        if state.event.query():
            return
        stream.wait_event(state.event)

    def _mark_transfer_written(self, stream, slots: Sequence[int]) -> None:
        for slot in slots:
            event = self._acquire_slot_event(slot)
            event.record(stream)
            self._active[slot] = _ActiveEvent(event=event, from_transfer=True)

    def _referenced_events(self) -> set[int]:
        return {id(state.event) for state in self._active.values()}

    def _acquire_slot_event(self, slot: int):
        pool = self._slot_event_pool.setdefault(slot, [])
        active = self._referenced_events()
        for event in pool:
            if id(event) not in active and event.query():
                return event
        event = self._api.new_event()
        pool.append(event)
        return event

    def _acquire_compute_event(self):
        active = self._referenced_events()
        for event in self._compute_event_pool:
            if id(event) not in active and event.query():
                return event
        event = self._api.new_event()
        self._compute_event_pool.append(event)
        return event

    def num_events(self) -> int:
        return sum(len(pool) for pool in self._slot_event_pool.values()) + len(
            self._compute_event_pool
        )

    def close(self) -> None:
        """Drop stream and event references; the caller must have drained the device."""
        self._drain_wait_timing()
        self._pending_wait_timing = None
        self._h2d_stream = None
        self._d2d_stream = None
        self._slot_event_pool.clear()
        self._compute_event_pool.clear()
        self._active.clear()
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    def metrics(self) -> dict:
        self._drain_wait_timing()
        c = self.counters
        return {
            "h2d_pages": c.h2d_pages,
            "h2d_bytes": c.h2d_bytes,
            "d2d_pages": c.d2d_pages,
            "d2d_bytes": c.d2d_bytes,
            "wait_calls": c.wait_calls,
            "sampled_waits": c.sampled_waits,
            "exposed_wait_ms": c.exposed_wait_ms,
            "exposed_wait_ms_per_demand_page": (
                c.exposed_wait_ms / c.h2d_pages if c.h2d_pages else 0.0
            ),
            "max_exposed_wait_ms": c.max_exposed_wait_ms,
            "num_events": self.num_events(),
        }
