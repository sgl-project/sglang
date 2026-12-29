import contextlib
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe.paged_prefetch import (
    AscendEagerPrefetchBackend,
    RouteHistory,
    _LayerPrefetchState,
    fixed_layer_budget,
    next_gate_candidates,
)
from sglang.srt.layers.moe.paged_experts.prefetch import (
    EagerPrefetchBackend,
    GraphPrefetchBackend,
    GraphPrefetchDescriptor,
)
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="full-test-1-npu-a3", nightly=True)


class Stream:
    def __init__(self):
        self.waits = []

    def wait_event(self, event):
        assert event.recorded
        self.waits.append(event)


class Event:
    def __init__(self, **kwargs):
        self.recorded = False
        self.timing = kwargs.get("enable_timing", False)

    def record(self, stream):
        self.recorded = True

    def query(self):
        return self.recorded

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return 0.0


class TestAscendPagedPrefetch(CustomTestCase):
    def test_budget_hook_and_validation(self):
        page = 9 * 2**20
        cap = fixed_layer_budget(0, 48 * 10 * page, 48, heat={0: 1.0}, load=0.5)
        self.assertEqual(cap, 10 * page)
        self.assertIsNone(fixed_layer_budget(0, 0, 48))
        with self.assertRaises(ValueError):
            fixed_layer_budget(0, -1, 48)
        with self.assertRaises(ValueError):
            fixed_layer_budget(0, 1024, 0)

    def test_eager_and_graph_prefetch_contracts(self):
        self.assertFalse(EagerPrefetchBackend.is_graph_compatible)
        self.assertTrue(GraphPrefetchBackend.is_graph_compatible)
        desc = GraphPrefetchDescriptor(
            candidate_ids=torch.zeros(4, dtype=torch.int32),
            candidate_scores=torch.zeros(4, dtype=torch.float32),
            slot_expert=torch.zeros(8, dtype=torch.int32),
            expert_slot=torch.full((16,), -1, dtype=torch.int32),
            slot_lastuse=torch.zeros(8, dtype=torch.int32),
            src_indices=torch.zeros(4, dtype=torch.int32),
            dst_indices=torch.zeros(4, dtype=torch.int32),
            copy_count=torch.zeros(1, dtype=torch.int32),
            host_ptrs=torch.zeros(2, dtype=torch.int64),
            device_ptrs=torch.zeros(2, dtype=torch.int64),
            row_bytes=torch.zeros(2, dtype=torch.int64),
        )
        self.assertEqual(desc.candidate_ids.numel(), 4)
        with patch(
            "sglang.srt.layers.moe.paged_experts.prefetch.is_device_stream_capturing",
            return_value=True,
        ):
            with self.assertRaises(RuntimeError):
                EagerPrefetchBackend._assert_not_capturing(torch.device("cpu"))

    def test_gate_predictor_single_multi_row_and_margin(self):
        gate = torch.eye(4)
        hidden = torch.tensor([[5.0, 2.2, 2.0, 0.0], [0.0, 1.0, 9.0, 0.5]])
        self.assertEqual(next_gate_candidates(hidden, gate, 2).tolist(), [0, 1])
        self.assertEqual(
            next_gate_candidates(hidden, gate, 1, multi_row=True).tolist(), [2, 0]
        )
        filtered = next_gate_candidates(hidden[:1], gate, 2, margin=0.5)
        self.assertEqual(filtered.tolist(), [0, -1])

    def test_route_history_bounds_memory_and_skips_resident(self):
        history = RouteHistory(2)
        self.assertIsNone(history.candidate((3, 2), {}))
        history.observe((1, 7))
        self.assertEqual(history.candidate((3, 2), {1}), 7)
        history.observe((0, 1))
        self.assertIsNone(history.candidate((3,), {0, 1}))
        history.observe((4,))
        self.assertIsNone(history.candidate((5, 6), {}))
        history.observe((2,))
        self.assertNotIn(3, history.routes)

    def test_staging_promotion_and_zero_hot_event_query(self):
        class NoQueryEvent(Event):
            def query(self):
                if not self.timing:
                    raise AssertionError(
                        "Hot path must not poll non-timing event.query()"
                    )
                return super().query()

        current = Stream()
        backend_npu = SimpleNamespace(
            Stream=Stream,
            Event=NoQueryEvent,
            current_stream=lambda d: current,
            stream=lambda s: contextlib.nullcontext(),
            device=lambda d: contextlib.nullcontext(),
            max_memory_allocated=lambda d: 1024,
            max_memory_reserved=lambda d: 2048,
        )
        host0 = torch.arange(16).view(8, 2)
        host1 = host0 + 100
        table0 = host0[:2].clone()
        table1 = host1[:2].clone()
        layer0 = SimpleNamespace(
            w13_weight=SimpleNamespace(data=table0),
            w2_weight=SimpleNamespace(data=table1),
        )
        policy = LRUPolicy(2)
        method = SimpleNamespace(
            store=SimpleNamespace(host={"w13_weight": host0, "w2_weight": host1}),
            policy=policy,
            num_experts=8,
            num_resident=2,
        )
        state = _LayerPrefetchState(
            layer0, method, staging_count=2, top_k=2, rotate_slots=True
        )
        prev = NoQueryEvent()
        prev.record(current)
        state.last_use[2] = prev
        with (
            patch.object(torch, "npu", backend_npu, create=True),
            patch(
                "sglang.srt.layers.moe.paged_experts.prefetch.is_device_stream_capturing",
                return_value=False,
            ),
        ):
            pf = AscendEagerPrefetchBackend(
                torch.device("cpu"),
                [state],
                prefetch=True,
                predictor="inline",
                prefetch_max=2,
                wait_sample=16,
            )
            with torch.npu.stream(pf.side):
                pf._stage(state, (5, 6))
            self.assertIn(5, state.staged_pages)
            self.assertIn(6, state.staged_pages)
            wave = policy.place([1, 5])
            phys_waves = pf.promote_waves(layer0, [wave])
            self.assertEqual(phys_waves, [[1, 2]])
            pf.page_in_wave(layer0, wave, method.store)
            pf.after_wave_compute(layer0, wave)
            pf.finish_step(layer0)
            snap = pf.snapshot()
        self.assertIn(prev, pf.side.waits)
        self.assertTrue(torch.equal(layer0.w13_weight.data[2], host0[5]))
        self.assertTrue(torch.equal(layer0.w2_weight.data[2], host1[5]))
        self.assertEqual(snap["prefetches"], 2)
        self.assertEqual(snap["useful_prefetches"], 1)
        self.assertEqual(snap["useless_prefetches"], 1)
        self.assertEqual(snap["d2d_bytes"], 0)
        self.assertEqual(snap["h2d_bytes"], 2 * state.page_bytes)

    def test_failed_background_prefetch_clears_pending_and_recovers(self):
        current = Stream()
        backend_npu = SimpleNamespace(
            Stream=Stream,
            Event=Event,
            current_stream=lambda d: current,
            stream=lambda s: contextlib.nullcontext(),
            device=lambda d: contextlib.nullcontext(),
            max_memory_allocated=lambda d: 0,
            max_memory_reserved=lambda d: 0,
        )
        submitted = []

        class StubPool:
            def submit(self, fn, *args):
                submitted.append((fn, args))
                fut = Future()
                fut.set_result(None)
                return fut

            def shutdown(self, wait=True):
                pass

        host0 = torch.zeros((4, 2))
        layer = SimpleNamespace(w13_weight=SimpleNamespace(data=host0[:2].clone()))
        method = SimpleNamespace(
            store=SimpleNamespace(host={"w13_weight": host0}),
            policy=LRUPolicy(2),
            num_experts=4,
            num_resident=2,
        )
        state = _LayerPrefetchState(layer, method, staging_count=1, top_k=2)
        with patch.object(torch, "npu", backend_npu, create=True):
            pf = AscendEagerPrefetchBackend(
                torch.device("cpu"), [state], prefetch=True, predictor="inline"
            )
            pf.pool = StubPool()
            failed = Future()
            failed.set_exception(RuntimeError("simulated prefetch error"))
            pf.pending = failed
            with self.assertLogs(
                "sglang.srt.hardware_backend.npu.moe.paged_prefetch", level="WARNING"
            ):
                pf._submit_gate_worker(torch.zeros((1, 2)), None, state)
            self.assertIsNot(pf.pending, failed)
            self.assertEqual(len(submitted), 1)
            failed2 = Future()
            failed2.set_exception(RuntimeError("simulated snapshot error"))
            pf.pending = failed2
            with self.assertLogs(
                "sglang.srt.hardware_backend.npu.moe.paged_prefetch", level="WARNING"
            ):
                self.assertTrue(pf._reap_pending(wait=True))
            self.assertIsNone(pf.pending)


if __name__ == "__main__":
    unittest.main()
