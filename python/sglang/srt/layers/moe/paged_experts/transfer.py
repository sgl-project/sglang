"""Stream ownership of the fixed eager expert table. Only routed waves change its LRU.

The last S of K rows stage predictions. A demand miss copies from a staged row (D2D)
when available, otherwise from HostExpertStore. A copy event covers every tensor of an
expert. The compute stream waits on the events for its wave, and the next writer of a
slot waits on its readers. Predictions never write a compute slot.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch.profiler import record_function

# Opt-in accelerator-profile markers around copy submissions and compute-stream
# waits (benchmark/paged_experts/profile_waits.py consumes them). Off by default;
# when off, the guarded paths are a single attribute check. Tests may patch this.
MARKERS = os.environ.get(
    "SGLANG_PAGED_EXPERTS_PROFILE_MARKERS", ""
).strip().lower() not in (
    "",
    "0",
    "false",
    "off",
)


@lru_cache(maxsize=16)
def _copy_streams(device):
    # Share two streams per device across the layers. In particular an unrelated
    # demand H2D must not sit behind a queue of speculative copies on one stream.
    dev = torch.get_device_module(device)
    return dev.Stream(device=device), dev.Stream(device=device)


class _DeviceCopies:
    def __init__(self, store, layer, num_slots, num_experts):
        self.store = store
        tables = {name: getattr(layer, name).detach() for name in store.host}
        self.device = next(iter(tables.values())).device
        self.row_bytes = 0
        for name, tensor in tables.items():
            host = store.host[name]
            if (
                host.shape[0] != num_experts
                or tensor.shape != (num_slots, *host.shape[1:])
                or tensor.dtype != host.dtype
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"Incompatible eager expert table or host rows: {name}"
                )
            self.row_bytes += host[0].numel() * host.element_size()
        # Retain the final tensors, not a reference cycle through layer.quant_method.
        self.layer = SimpleNamespace(**tables)
        self.dev = torch.get_device_module(self.device)
        self.demand, self.speculative = _copy_streams(self.device)
        self.initial = self.record(self.compute())
        for stream in (self.demand, self.speculative):
            stream.wait_event(self.initial)

    def compute(self):
        return self.dev.current_stream(self.device)

    def record(self, stream):
        done = self.dev.Event()
        done.record(stream)
        return done

    def copy(self, stream, expert, dst, src=None):
        with self.dev.stream(stream):
            if src is None:
                self.store.page_in(self.layer, [(expert, dst)])
            else:
                for name in self.store.host:
                    table = getattr(self.layer, name)
                    table[dst].copy_(table[src], non_blocking=True)
            return self.record(stream)


@dataclass
class _Counters:
    requested_pages: int = 0
    ready_hits: int = 0
    demand_h2d_bytes: int = 0
    prefetch_h2d_bytes: int = 0
    d2d_bytes: int = 0
    prefetch_submitted: int = 0
    prefetch_used: int = 0
    prefetch_unused: int = 0
    wait_events: int = 0
    writer_backpressure_events: int = 0


def _busy(event):
    return event is not None and not event.query()


class EagerTransfer:
    """Device operations over an existing LRUPolicy, bounded by its physical slot table.

    ``demand`` serializes host plans until the last kernel of each step is submitted.
    Device work can outlive the lock. ``wave`` protects that work with per-slot events,
    also if the caller exits the wave early. ``prefetch`` is best effort and never
    waits for a demand, a busy staging slot or an unfinished prediction.
    """

    @classmethod
    def for_layer(cls, store, policy, layer, num_experts, staging_slots):
        from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

        if type(store).page_in is not HostExpertStore.page_in:
            raise ValueError(
                "Async eager paging requires the fully host-resident store"
            )
        copies = _DeviceCopies(
            store, layer, policy.num_slots + staging_slots, num_experts
        )
        return cls(policy, num_experts, staging_slots, copies)

    def __init__(self, policy, num_experts, staging_slots, copies):
        self.active = policy.num_slots
        self.total = self.active + staging_slots
        if not 0 <= staging_slots < self.total <= num_experts:
            raise ValueError("Require 0 <= staging_slots < total slots <= expert count")
        self.policy = policy
        self.num_experts = num_experts
        self.copies = copies
        # Profile markers: "<arm>/<layer>" set by the owner when MARKERS is on.
        self.marker_base = ""
        self._marker_seq = 0
        self._writes = [copies.initial] * self.total
        self._readers = [
            {} for _ in range(self.active)
        ]  # latest read per compute stream
        self._promotions = {}  # staging slot -> last D2D that reads it
        self._staged = OrderedDict()  # expert -> staging slot, LRU first
        self._stats = _Counters()
        self._lock = threading.RLock()
        self._admission = threading.Lock()
        self._demands = 0
        self._closed = False
        self._failed = False

    def _check_open(self):
        if self._closed or self._failed:
            raise RuntimeError("Async eager expert transfer is closed or failed")

    @contextmanager
    def demand(self):
        with self._admission:
            self._demands += 1
        try:
            with self._lock:
                self._check_open()
                yield
        finally:
            with self._admission:
                self._demands -= 1

    def _has_demand(self):
        with self._admission:
            return self._demands > 0

    def _stage_victim(self):
        occupied = set(self._staged.values())
        for slot in range(self.active, self.total):
            if slot not in occupied and not _busy(self._promotions.get(slot)):
                return slot
        for expert, slot in self._staged.items():
            if not _busy(self._writes[slot]):
                del self._staged[expert]
                self._stats.prefetch_unused += 1
                return slot
        return None

    def _marker(self, kind, slot):
        """The next write marker key: <arm>/<layer>/<sequence>/<kind>/<slot>."""
        self._marker_seq += 1
        return f"{self.marker_base}/{self._marker_seq}/{kind}/{slot}"

    def _copy(self, stream, expert, slot, src=None):
        label = None
        if MARKERS and self.marker_base:
            kind = (
                "promote_d2d"
                if src is not None
                else (
                    "prefetch_h2d"
                    if stream is self.copies.speculative
                    else "demand_h2d"
                )
            )
            label = self._marker(kind, slot)
        try:
            if label is None:
                done = self.copies.copy(stream, expert, slot, src)
            else:
                with record_function(f"paged_experts/write/{label}"):
                    done = self.copies.copy(stream, expert, slot, src)
                done._paged_writer = label
        except BaseException:
            # A copy can fail between tensors of a page. Never publish a partial
            # page and drain any already-submitted DMA before releasing its storage.
            self._failed = True
            stream.synchronize()
            raise
        self._writes[slot] = done
        return done

    def prefetch(self, expert_ids):
        if self.active == self.total or not self._lock.acquire(blocking=False):
            return 0
        try:
            self._check_open()
            submitted = 0
            for expert in expert_ids:
                if self._has_demand() or submitted == self.total - self.active:
                    break
                if not 0 <= expert < self.num_experts or expert in self.policy.resident:
                    continue
                if expert in self._staged:
                    self._staged.move_to_end(expert)
                    continue
                slot = self._stage_victim()
                if slot is None:
                    break
                self._copy(self.copies.speculative, expert, slot)
                self._staged[expert] = slot
                self._stats.prefetch_submitted += 1
                self._stats.prefetch_h2d_bytes += self.copies.row_bytes
                submitted += 1
            return submitted
        finally:
            self._lock.release()

    def _load(self, expert, slot):
        stream = self.copies.demand
        # Limit outstanding demand writes to one per physical compute slot. Only
        # a saturated slot can apply host backpressure, never an unrelated page.
        if _busy(self._writes[slot]):
            self._stats.writer_backpressure_events += 1
            self._writes[slot].synchronize()
        for read in self._readers[slot].values():
            if _busy(read):
                stream.wait_event(read)
        self._readers[slot].clear()
        src = self._staged.get(expert)
        if src is not None:
            if _busy(self._writes[src]):
                stream.wait_event(self._writes[src])
            self._promotions[src] = self._copy(stream, expert, slot, src)
            del self._staged[expert]
            self._stats.prefetch_used += 1
            self._stats.d2d_bytes += self.copies.row_bytes
        else:
            self._copy(stream, expert, slot)
            self._stats.demand_h2d_bytes += self.copies.row_bytes

    @contextmanager
    def wave(self, wave):
        """Inside demand(): commit this wave only, then lease its slots to compute."""
        self._check_open()
        compute = self.copies.compute()
        try:
            placed = self.policy.place(wave.experts)
            if placed != wave:
                raise RuntimeError("Async expert plan no longer matches residency")
            loads = dict(wave.loads)
            for expert, slot in zip(wave.experts, wave.slots):
                self._stats.requested_pages += 1
                if expert in loads:
                    self._load(expert, slot)
                elif not _busy(self._writes[slot]):
                    self._stats.ready_hits += 1
            # The combining runner routes a fully padded wave to slot 0 at zero
            # weight. This kernel can still read that slot, but requested no page.
            read_slots = wave.slots or (0,)
            for slot in read_slots:
                if _busy(self._writes[slot]):
                    # The literal wait line is a callsite contract: the profile
                    # analyzer (benchmark/paged_experts/profile_waits.py) matches
                    # stack frames against exactly this source line. With markers
                    # on, the exposed wait also runs inside its paired scope.
                    writer = self._writes[slot]
                    key = getattr(writer, "_paged_writer", None)
                    if key is None:
                        compute.wait_event(self._writes[slot])
                    else:
                        with record_function(f"paged_experts/wait/{key}"):
                            compute.wait_event(self._writes[slot])
                    self._stats.wait_events += 1
        except BaseException:
            self._failed = True
            raise
        try:
            yield
        finally:
            # Kernels may have been submitted even if a later runner operation raised.
            try:
                read = self.copies.record(compute)
                for slot in read_slots:
                    readers = self._readers[slot]
                    for stream in list(readers):
                        if stream != compute and not _busy(readers[stream]):
                            del readers[stream]
                    readers[compute] = read
            except BaseException:
                self._failed = True
                compute.synchronize()
                raise

    def snapshot(self):
        """Cumulative page counts and transfer bytes, plus instantaneous occupancies.

        In-flight destinations and occupied staging rows are subsets of the fixed
        K-row budget. ``wait_events`` counts device dependencies. Measure the actual
        duration of those waits with the accelerator profiler.
        """
        with self._lock:
            row = self.copies.row_bytes
            return dict(
                **asdict(self._stats),
                demand_misses=self._stats.requested_pages - self._stats.ready_hits,
                prefetch_pending=len(self._staged),
                prefetch_unused_bytes=self._stats.prefetch_unused * row,
                prefetch_occupied_bytes=len(self._staged) * row,
                page_bytes=row,
                budget_bytes=self.total * row,
                resident_bytes=self.active * row,
                staging_bytes=(self.total - self.active) * row,
                inflight_bytes=sum(_busy(e) for e in self._writes) * row,
            )

    def close(self):
        """Drain this layer's writes and readers, including unused speculative work."""
        with self._lock:
            if self._closed:
                return
            for events in self._readers:
                for event in events.values():
                    event.synchronize()
                events.clear()
            for event in self._writes:
                if event is not None:
                    event.synchronize()
            self._stats.prefetch_unused += len(self._staged)
            self._staged.clear()
            self._promotions.clear()
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()
