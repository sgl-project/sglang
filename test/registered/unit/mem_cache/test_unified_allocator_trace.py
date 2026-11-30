"""Regression checks for allocator trace scenarios and configuration selection."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.kv.alloc import band as band_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_trace import (
    ADAPTERS,
    HostModel,
    TraceConfig,
    apply_op,
    corner_states,
    record_run,
    replay_run,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MANUAL = Path(__file__).resolve().parents[3] / "manual" / "mem_cache"


class _SharedCapacityAdapter:
    """Finite storage boundary: tokens and state slots consume the same capacity."""

    capacity = 1024

    def __init__(self, config):
        self.page_size = config.page_size
        self.state_allocator = SimpleNamespace(size=self.capacity)
        self.tokens = set()
        self.states = set()
        self.next_token = 0

    def alloc(self, n):
        if len(self.tokens) + len(self.states) + n > self.capacity:
            return None
        ids = list(range(self.next_token, self.next_token + n))
        self.next_token += n
        self.tokens.update(ids)
        return ids

    def extend(self, tokens, n):
        return self.alloc(n)

    def free(self, ids):
        self.tokens.difference_update(ids)

    def state_alloc(self, n):
        if len(self.tokens) + len(self.states) + n > self.capacity:
            return None
        ids = [i for i in range(self.capacity) if i not in self.states][:n]
        self.states.update(ids)
        return ids

    def state_free(self, ids):
        self.states.difference_update(ids)

    def prepare_state(self, n):
        pass

    def observables(self):
        return {"tokens": sorted(self.tokens), "states": sorted(self.states)}


class TestUnifiedAllocatorTrace(CustomTestCase):
    def test_state_exhaustion_scenario_checks_refusal_and_recovery(self):
        """A fixed number of state takes can miss exhaustion as pool capacity grows."""
        scenario = json.loads(
            (_MANUAL / "unified_trace_scenarios/state_slots_exhausted.json").read_text()
        )
        config = TraceConfig(chain="mamba", page_size=16, device="cpu")
        with patch.dict(ADAPTERS, trace_test=_SharedCapacityAdapter):
            records = record_run(
                config, ops=scenario["ops"], adapter_name="trace_test", full=True
            )
            refusals = [
                i
                for i, rec in enumerate(records)
                if rec["op"]["op"] == "state_alloc" and rec["out"] is None
            ]
            self.assertTrue(refusals)
            first_free = next(
                i for i, rec in enumerate(records) if rec["op"]["op"] == "free"
            )
            self.assertLess(refusals[-1], first_free)
            self.assertEqual(len(records[-3]["out"]), 2)
            self.assertEqual(len(records[-1]["out"]), 1)
            self.assertNotIn("state_fill", {rec["op"]["op"] for rec in records})
            self.assertIsNone(
                replay_run(config, records, adapter_name="trace_test", full=True)
            )
            with patch.object(_SharedCapacityAdapter, "capacity", 1025):
                self.assertIsNotNone(
                    replay_run(config, records, adapter_name="trace_test", full=True)
                )

    def test_state_full_corner_exhausts_more_than_512_slots(self):
        """The state-full prefix must leave no further slot available."""
        config = TraceConfig(chain="mamba", page_size=64, device="cpu")
        adapter, model = _SharedCapacityAdapter(config), HostModel()
        for op in corner_states(config)["state_full"]:
            apply_op(adapter, model, op)
        self.assertIsNone(adapter.state_alloc(1))
        self.assertEqual(len(model.states), adapter.state_allocator.size)


class TestBuilderAdapterRoundTrip(CustomTestCase):
    """A short seeded trace records through the real allocator and replays
    clean on every chain, its pending pages read from the band's ledger."""

    def test_a_seeded_trace_records_and_replays(self):
        # On the CPU there is no stream to order behind a forward: a settle's
        # wait has nothing to do (`FakeEvent` completion stays the trace's).
        no_stream_wait = patch.object(
            band_module, "wait_signals", lambda *args, **kwargs: None
        )
        with no_stream_wait:
            self._record_and_replay()

    def _record_and_replay(self):
        for chain in ("swa", "mamba", "tri"):
            for page_size in (1, 4):
                config = TraceConfig(chain=chain, page_size=page_size, device="cpu")
                with self.subTest(config=config.key()):
                    records = record_run(config, seed=7, steps=60, full=True)
                    self.assertEqual(len(records), 60)
                    pending = [
                        key for key in records[-1]["obs"] if key.endswith(".pending")
                    ]
                    self.assertTrue(pending)
                    self.assertIsNone(replay_run(config, records, full=True))


if __name__ == "__main__":
    unittest.main()
