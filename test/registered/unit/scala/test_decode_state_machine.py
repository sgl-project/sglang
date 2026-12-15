# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from sglang.srt.scala.decode_state_machine import (
    SCALA_STATE_CONSUMED,
    SCALA_STATE_READY,
    DecodeGraphStateMachine,
)
from sglang.srt.scala.kimi import (
    KIMI_ARENA_COUNT,
    KIMI_KDA_SLOT_BASE,
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_LAYER_COUNT,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
    KIMI_MLA_SLOT_BASE,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def kimi_decode_state_slots():
    """Slot per layer in consumer order: family slot base + ordinal parity."""
    slots = {}
    for base, layer_ids in (
        (KIMI_KDA_SLOT_BASE, KIMI_LINEAR_48B_KDA_LAYER_IDS),
        (KIMI_MLA_SLOT_BASE, KIMI_LINEAR_48B_MLA_LAYER_IDS),
    ):
        for ordinal, layer_id in enumerate(layer_ids):
            slots[layer_id] = base + ordinal % KIMI_ARENA_COUNT
    return tuple(slots[layer] for layer in range(KIMI_LINEAR_48B_LAYER_COUNT))


class CaptureHarness:
    def __init__(self, consumer_slots):
        self.log = []
        self.active_stream = None
        self.next_event = 0
        self.main_stream = self.Stream(self, "main", 101)
        self.state_streams = tuple(
            self.Stream(self, f"state{slot}", 200 + slot)
            for slot in range(max(consumer_slots) + 1)
        )
        self.machine = DecodeGraphStateMachine(
            state=SimpleNamespace(device="cuda"),
            state_streams=self.state_streams,
            consumer_order=tuple(range(len(consumer_slots))),
            consumer_state_slots=consumer_slots,
            state_wait=self.state_wait,
            state_write=self.state_write,
            current_stream=lambda _device: self.main_stream,
            event_factory=self.new_event,
            stream_context=self.use_stream,
        )

    class Stream:
        def __init__(self, harness, name, pointer):
            self.harness = harness
            self.name = name
            self.cuda_stream = pointer

        def wait_event(self, event):
            self.harness.log.append(("wait_event", self.name, event.name))

    class Event:
        def __init__(self, harness, name):
            self.harness = harness
            self.name = name

        def record(self, stream):
            self.harness.log.append(("record", self.name, stream.name))

    def new_event(self):
        event = self.Event(self, f"event{self.next_event}")
        self.next_event += 1
        return event

    @contextmanager
    def use_stream(self, stream):
        prior, self.active_stream = self.active_stream, stream
        try:
            yield
        finally:
            self.active_stream = prior

    def state_wait(self, _state, slot, value):
        self.log.append(("state_wait", self.active_stream.name, slot, value))

    def state_write(self, _state, slot, value):
        self.log.append(("state_write", self.active_stream.name, slot, value))

    def capture(self):
        start = len(self.log)
        for consumer_id in self.machine.consumer_order:
            self.machine.begin_consumer(consumer_id)
            self.log.append(("consume", consumer_id))
            self.machine.end_consumer(consumer_id)
        self.machine.finish_capture()
        return self.log[start:]


def normalized_topology(log):
    event_names = {}

    def normalize(value):
        if isinstance(value, str) and value.startswith("event"):
            if value not in event_names:
                event_names[value] = f"event{len(event_names)}"
            return event_names[value]
        return value

    return [tuple(normalize(value) for value in entry) for entry in log]


class TestDecodeGraphStateMachine(unittest.TestCase):
    def test_dense_two_slot_ready_consumed_and_tail_join_topology(self):
        slots = (0, 1, 0, 1)
        harness = CaptureHarness(slots)
        log = harness.capture()

        ready_positions = [
            index for index, entry in enumerate(log) if entry[0] == "state_wait"
        ]
        consume_positions = [
            index for index, entry in enumerate(log) if entry[0] == "consume"
        ]
        consumed_positions = [
            index for index, entry in enumerate(log) if entry[0] == "state_write"
        ]
        self.assertEqual(len(ready_positions), len(slots))
        self.assertEqual(len(consume_positions), len(slots))
        self.assertEqual(len(consumed_positions), len(slots))
        self.assertEqual(SCALA_STATE_READY, 1)
        self.assertEqual(SCALA_STATE_CONSUMED, 0)
        self.assertEqual(
            [log[position][3] for position in ready_positions],
            [SCALA_STATE_READY] * len(slots),
        )
        self.assertEqual(
            [log[position][3] for position in consumed_positions],
            [SCALA_STATE_CONSUMED] * len(slots),
        )
        for ready, consume, consumed in zip(
            ready_positions, consume_positions, consumed_positions
        ):
            self.assertLess(ready, consume)
            self.assertLess(consume, consumed)

        self.assertEqual(
            log[-4:],
            [
                ("record", "event10", "state0"),
                ("wait_event", "main", "event10"),
                ("record", "event11", "state1"),
                ("wait_event", "main", "event11"),
            ],
        )
        self.assertEqual(len(harness.machine.retained_events), 12)
        self.assertIsNone(harness.machine.main_stream_pointer)

    def test_kimi_four_slot_topology_is_static_across_captures(self):
        slots = kimi_decode_state_slots()
        self.assertEqual(
            slots,
            (
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                2,
            ),
        )

        harness = CaptureHarness(slots)
        first = harness.capture()
        second = harness.capture()
        self.assertEqual(normalized_topology(first), normalized_topology(second))

        consumed_order = [entry[1] for entry in first if entry[0] == "consume"]
        self.assertEqual(consumed_order, list(range(27)))
        wait_slots = [entry[2] for entry in first if entry[0] == "state_wait"]
        write_slots = [entry[2] for entry in first if entry[0] == "state_write"]
        wait_values = [entry[3] for entry in first if entry[0] == "state_wait"]
        write_values = [entry[3] for entry in first if entry[0] == "state_write"]
        self.assertEqual(wait_slots, list(slots))
        self.assertEqual(write_slots, list(slots))
        self.assertEqual(wait_values, [SCALA_STATE_READY] * len(slots))
        self.assertEqual(write_values, [SCALA_STATE_CONSUMED] * len(slots))

        tail = first[-8:]
        self.assertEqual(
            [entry[2] for entry in tail if entry[0] == "record"],
            ["state0", "state1", "state2", "state3"],
        )
        self.assertEqual(
            [entry[1] for entry in tail if entry[0] == "wait_event"],
            ["main", "main", "main", "main"],
        )
        self.assertEqual(set(slots), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
