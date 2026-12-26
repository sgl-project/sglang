# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Any, Optional

import torch

SCALA_STATE_CONSUMED = 0
SCALA_STATE_READY = 1
SCALA_STATE_TRANSITIONS = (
    (SCALA_STATE_CONSUMED, SCALA_STATE_READY),
    (SCALA_STATE_READY, SCALA_STATE_CONSUMED),
)


class DecodeGraphStateMachine:
    """Capture fixed READY/CONSUMED branches for an ordered consumer topology."""

    def __init__(
        self,
        *,
        state: Any,
        state_streams: Sequence[Any],
        consumer_order: Sequence[int],
        consumer_state_slots: Sequence[int],
        state_wait: Callable[[Any, int, int], None],
        state_write: Callable[[Any, int, int], None],
        current_stream: Optional[Callable[[Any], Any]] = None,
        event_factory: Optional[Callable[[], Any]] = None,
        stream_context: Optional[Callable[[Any], AbstractContextManager]] = None,
    ) -> None:
        self.state = state
        self.state_streams = tuple(state_streams)
        self.consumer_order = tuple(consumer_order)
        self.consumer_state_slots = tuple(consumer_state_slots)
        if not self.consumer_order:
            raise ValueError("SCALA decode graph requires at least one consumer")
        if len(self.consumer_order) != len(self.consumer_state_slots):
            raise ValueError("SCALA decode consumer and state-slot counts must match")
        if len(self.consumer_order) != len(set(self.consumer_order)):
            raise ValueError("SCALA decode graph consumers must be unique")
        if not self.state_streams:
            raise ValueError("SCALA decode graph requires at least one state stream")
        if any(
            slot < 0 or slot >= len(self.state_streams)
            for slot in self.consumer_state_slots
        ):
            raise ValueError("SCALA decode consumer targets an invalid state slot")

        self._state_wait = state_wait
        self._state_write = state_write
        self._current_stream = current_stream or torch.cuda.current_stream
        self._event_factory = event_factory or torch.cuda.Event
        self._stream_context = stream_context or torch.cuda.stream

        self.main_stream_pointer: Optional[int] = None
        self.next_consumer = 0
        self.pending_consumer: Optional[int] = None
        self.started_slots = [False] * len(self.state_streams)
        self.events: list[Any] = []
        self.retained_events: list[Any] = []

    def _new_event(self) -> Any:
        event = self._event_factory()
        self.events.append(event)
        return event

    def begin_consumer(self, consumer_id: int) -> None:
        main_stream = self._current_stream(self.state.device)
        main_stream_pointer = main_stream.cuda_stream
        if self.main_stream_pointer is None:
            # The prior capture has ended, so only this capture's dependency
            # events need to remain alive through capture_end().
            self.retained_events = []
            self.main_stream_pointer = main_stream_pointer
        elif main_stream_pointer != self.main_stream_pointer:
            raise RuntimeError("SCALA decode graph capture changed main streams")
        if self.pending_consumer is not None:
            raise RuntimeError("SCALA decode state consumers may not overlap")
        if self.next_consumer >= len(self.consumer_order):
            raise RuntimeError("SCALA decode graph has no remaining state consumers")

        expected = self.consumer_order[self.next_consumer]
        if consumer_id != expected:
            raise RuntimeError(
                "SCALA decode graph consumers must be captured in order; "
                f"expected {expected}, got {consumer_id}"
            )

        slot = self.consumer_state_slots[self.next_consumer]
        state_stream = self.state_streams[slot]
        if not self.started_slots[slot]:
            fork = self._new_event()
            fork.record(main_stream)
            state_stream.wait_event(fork)
            self.started_slots[slot] = True

        ready = self._new_event()
        with self._stream_context(state_stream):
            self._state_wait(self.state, slot, SCALA_STATE_READY)
            ready.record(state_stream)
        main_stream.wait_event(ready)
        self.pending_consumer = consumer_id

    def end_consumer(self, consumer_id: int) -> None:
        if self.pending_consumer != consumer_id:
            raise RuntimeError(
                "SCALA decode state completion does not match its READY wait"
            )
        main_stream = self._current_stream(self.state.device)
        if main_stream.cuda_stream != self.main_stream_pointer:
            raise RuntimeError("SCALA decode graph capture changed main streams")

        slot = self.consumer_state_slots[self.next_consumer]
        attention_done = self._new_event()
        attention_done.record(main_stream)
        state_stream = self.state_streams[slot]
        with self._stream_context(state_stream):
            state_stream.wait_event(attention_done)
            self._state_write(self.state, slot, SCALA_STATE_CONSUMED)
        self.pending_consumer = None
        self.next_consumer += 1

    def finish_capture(self) -> None:
        if self.main_stream_pointer is None:
            return
        if self.pending_consumer is not None:
            raise RuntimeError("SCALA decode graph ended inside a state consumer")
        if self.next_consumer != len(self.consumer_order):
            raise RuntimeError("SCALA decode graph ended before every state transition")

        main_stream = self._current_stream(self.state.device)
        if main_stream.cuda_stream != self.main_stream_pointer:
            raise RuntimeError("SCALA decode graph capture changed main streams")
        for started, state_stream in zip(self.started_slots, self.state_streams):
            if not started:
                continue
            joined = self._new_event()
            joined.record(state_stream)
            main_stream.wait_event(joined)

        self.retained_events = self.events
        self.events = []
        self.main_stream_pointer = None
        self.next_consumer = 0
        self.pending_consumer = None
        self.started_slots = [False] * len(self.state_streams)
