"""Double-buffered prefetch of per-layer weights on a shared copy-engine stream pool."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


class SlotPrefetcher:
    """Copies unit ``u`` into slot ``u % num_slots`` across ``streams``, ahead of compute."""

    def __init__(
        self,
        copy_unit: Callable[[int, Sequence[torch.cuda.Stream]], None],
        *,
        num_slots: int,
        device: torch.device,
        streams: Optional[Sequence[torch.cuda.Stream]] = None,
    ):
        self._copy_unit = copy_unit
        self.num_slots = num_slots
        self._device = device
        self._streams: Tuple[torch.cuda.Stream, ...] = (
            tuple(streams)
            if streams is not None
            else (torch.cuda.Stream(device=device),)
        )
        self._ready = [
            tuple(torch.cuda.Event() for _ in self._streams) for _ in range(num_slots)
        ]
        self._consumed = [torch.cuda.Event() for _ in range(num_slots)]
        current = torch.cuda.current_stream(device)
        for ev in self._consumed:
            ev.record(current)
        # unit -> tuple of ready events (one per copy stream), for in-flight copies.
        self._pending: Dict[int, Tuple[torch.cuda.Event, ...]] = {}
        self._issued: List[int] = []

    def set_streams(self, streams: Sequence[torch.cuda.Stream]) -> None:
        """Rebind this prefetcher to a shared copy stream pool (before first forward)."""
        if self._pending:
            raise RuntimeError("SlotPrefetcher.set_streams called with pending copies")
        self._streams = tuple(streams)
        self._ready = [
            tuple(torch.cuda.Event() for _ in self._streams)
            for _ in range(self.num_slots)
        ]

    def issue(self, unit: int) -> None:
        if unit not in self._pending:
            self._issue(unit)
            self._issued.append(unit)

    def _issue(self, unit: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DWDP weight copies must be issued outside CUDA graph capture: run "
                "prefill eager or with the breakable prefill graph (the hooks are eager "
                "breaks), and disable decode / full graphs"
            )
        slot = unit % self.num_slots
        consumed = self._consumed[slot]
        # Every copy stream waits until compute has finished reading the slot's previous unit.
        for s in self._streams:
            s.wait_event(consumed)
        self._copy_unit(unit, self._streams)
        ready = self._ready[slot]
        for s, ev in zip(self._streams, ready):
            ev.record(s)
        self._pending[unit] = ready

    def wait(self, unit: int) -> None:
        if unit not in self._pending:
            self._issue(unit)
        current = torch.cuda.current_stream(self._device)
        for ev in self._pending.pop(unit):
            current.wait_event(ev)

    def release(self, unit: int) -> None:
        self._consumed[unit % self.num_slots].record(
            torch.cuda.current_stream(self._device)
        )

    def clear_issued(self) -> None:
        self._issued.clear()

    def wait_issued(self) -> None:
        issued, self._issued = self._issued, []
        current = torch.cuda.current_stream(self._device)
        for unit in issued:
            evs = self._pending.get(unit)
            if evs is not None:
                for ev in evs:
                    current.wait_event(ev)
