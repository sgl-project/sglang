import contextlib
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.hardware_backend.npu.moe.paged_plan import (
    fixed_layer_budget,
    group_routes,
    grouped_positions,
    resident_count,
)
from sglang.srt.hardware_backend.npu.moe.paged_transfer import (
    RouteHistory,
    Transfers,
    next_gate_candidates,
)
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy, plan_waves
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class Stream:
    def __init__(self):
        self.waits = []

    def wait_event(self, event):
        assert event.recorded
        self.waits.append(event)


class Event:
    def __init__(self, **kwargs):
        self.recorded = False

    def record(self, stream):
        self.recorded = True

    def query(self):
        return self.recorded

    def elapsed_time(self, end):
        return 0.0


class TestAscendPaging(CustomTestCase):
    def test_budget_and_multidevice_hook(self):
        page = 9 * 2**20
        self.assertEqual(resident_count(32, 128, 8, page, None), 32)
        cap = fixed_layer_budget(0, 48 * 10 * page, 48, heat={0: 1.0}, load=0.5)
        self.assertEqual(resident_count(32, 128, 8, page, cap), 9)
        with self.assertRaises(ValueError):
            resident_count(32, 128, 8, page, 8 * page)
        with self.assertRaises(ValueError):
            fixed_layer_budget(0, -1, 48)

    def test_waves_preserve_topk_order_and_padding(self):
        ids = [6, 1, 2, 3, 2, 6, 4, -1]
        groups = group_routes(ids, 8)
        policy = LRUPolicy(2)
        slots = [0, 1]
        output = [-1] * len(ids)
        for wave in plan_waves(policy, sorted(groups)):
            for expert, slot in wave.loads:
                slots[slot] = expert
            pos, counts = grouped_positions(wave, groups, len(slots))
            recovered = [e for e, count in zip(slots, counts) for _ in range(count)]
            for i, e in zip(pos, recovered, strict=True):
                output[i] = e
        self.assertEqual(output, ids)
        self.assertFalse(group_routes([], 8))
        with self.assertRaises(ValueError):
            group_routes([8], 8)

    def test_gate_predictor_single_and_multi_row(self):
        gate = torch.eye(3)
        hidden = torch.tensor([[4.0, 7.0, 0.0], [0.0, 1.0, 9.0]])
        self.assertEqual(next_gate_candidates(hidden, gate, 2).tolist(), [1, 0])
        self.assertEqual(
            next_gate_candidates(hidden, gate, 1, multi_row=True).tolist(), [2, 1]
        )

    def test_gate_margin_filters_low_confidence_candidates(self):
        gate = torch.eye(4)
        hidden = torch.tensor([[5.0, 2.2, 2.0, 0.0]])
        filtered = next_gate_candidates(hidden, gate, 2, margin=0.5)
        self.assertEqual(filtered.tolist(), [0, -1])
        backend = SimpleNamespace(
            Stream=Stream,
            Event=Event,
            device=lambda d: contextlib.nullcontext(),
        )
        target = SimpleNamespace(staging_count=2, policy=LRUPolicy(2))
        with patch.object(torch, "npu", backend, create=True):
            manager = Transfers(0, [target], rotate_slots=True)
            manager.prefetch_max = 1
        self.assertEqual(manager._cold_candidates([-1, 0, 3, 2], target), (3,))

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

    def test_rotation_preserves_logical_order_and_records_physical_slot(self):
        ready = object()
        layer = SimpleNamespace(
            staged_pages={6: (0, ready)},
            slot_map=[0, 1],
            stage_slots=[2],
        )
        policy = LRUPolicy(2)
        wave = policy.place([1, 6])
        manager = SimpleNamespace(add=lambda **counts: None)
        self.assertEqual(Transfers.promote(manager, layer, wave), {0: ready})
        self.assertEqual(layer.slot_map, [2, 1])
        self.assertEqual(layer.stage_slots, [0])
        self.assertFalse(layer.staged_pages)
        self.assertEqual(
            grouped_positions(wave, {1: [1], 6: [0]}, 3, layer.slot_map),
            ([1, 0], [0, 1, 1]),
        )

    def test_stale_prediction_and_d2d_promotion(self):
        current = Stream()
        backend = SimpleNamespace(
            Stream=Stream,
            Event=Event,
            stream=lambda s: contextlib.nullcontext(),
            device=lambda d: contextlib.nullcontext(),
        )
        host = torch.arange(16).view(8, 2)
        table = host[:3].clone()
        target = SimpleNamespace(
            epoch=4,
            staged=None,
            stage_release=None,
            slots=2,
            top_k=2,
            policy=LRUPolicy(2),
            page_bytes=16,
            tables=(table,),
            last_use=[None, None],
            lock=threading.RLock(),
            copy_host=lambda e, s: table[s].copy_(host[e]),
            copy_host_pages=lambda loads: [table[s].copy_(host[e]) for e, s in loads],
        )
        hidden = SimpleNamespace(record_stream=lambda s: None)
        with patch.object(torch, "npu", backend, create=True):
            manager = Transfers(0, [target], rotate_slots=False)
            manager.predict = lambda h, w, k: torch.tensor([1, 6])
            ready = Event()
            ready.record(current)
            manager._predict(hidden, None, target, 3, ready)
            self.assertIsNone(target.staged)
            manager._predict(hidden, None, target, 4, ready)
            self.assertEqual(list(target.policy.resident), [0, 1])
            self.assertEqual(target.staged[0], 6)
            old_use = Event()
            old_use.record(current)
            target.last_use[0] = old_use
            wave = target.policy.place([6, 7])
            manager.demand_wave(target, wave, current)
            self.assertIn(old_use, manager.demand.waits)
            self.assertTrue(torch.equal(table[:2], host[[6, 7]]))
            self.assertIsNone(target.staged)
            self.assertEqual(manager.stats["d2d_bytes"], 16)
            self.assertEqual(manager.stats["h2d_bytes"], 32)
            self.assertEqual(manager.stats["useful_prefetches"], 1)
            self.assertEqual(len(current.waits), 1)
            manager.demand_wave(target, target.policy.place([7, 6]), current)
            self.assertEqual(len(current.waits), 1)

    def test_rotated_staging_avoids_event_query_and_uses_views(self):
        class NoQueryEvent(Event):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.timing = kwargs.get("enable_timing", False)

            def query(self):
                if not self.timing:
                    raise AssertionError(
                        "Hot path must not poll non-timing event.query()"
                    )
                return super().query()

        current = Stream()
        backend = SimpleNamespace(
            Stream=Stream,
            Event=NoQueryEvent,
            stream=lambda s: contextlib.nullcontext(),
            device=lambda d: contextlib.nullcontext(),
        )
        host0 = torch.arange(16).view(8, 2)
        host1 = host0 + 100
        table0 = host0[:3].clone()
        table1 = host1[:3].clone()
        layer = SimpleNamespace(
            epoch=1,
            slots=2,
            staging_count=1,
            stage_slots=[2],
            slot_map=[0, 1],
            staged=None,
            staged_pages={},
            policy=LRUPolicy(2),
            page_bytes=16,
            tables=(table0, table1),
            host=(host0, host1),
            table_views=(
                tuple(table0[s] for s in range(3)),
                tuple(table1[s] for s in range(3)),
            ),
            host_views=(
                tuple(host0[e] for e in range(8)),
                tuple(host1[e] for e in range(8)),
            ),
            last_use=[None, None, None],
        )
        prev = NoQueryEvent()
        prev.record(current)
        layer.last_use[2] = prev
        with patch.object(torch, "npu", backend, create=True):
            manager = Transfers(0, [layer], rotate_slots=True)
            manager.wait_sample = 16
            manager.predict_from_candidates([0, 5, -1], layer)
            self.assertIn(prev, manager.side.waits)
            self.assertIn(5, layer.staged_pages)
            wave = layer.policy.place([1, 5])
            staged = manager.promote(layer, wave)
            manager.demand_wave(layer, wave, current, staged)
        self.assertEqual(manager.stats["prefetches"], 1)
        self.assertEqual(manager.stats["useful_prefetches"], 1)
        self.assertEqual(manager.stats["h2d_bytes"], 16)
        self.assertEqual(manager.stats["d2d_bytes"], 0)
        self.assertTrue(torch.equal(table0[layer.slot_map[0]], host0[5]))
        self.assertTrue(torch.equal(table1[layer.slot_map[0]], host1[5]))

    def test_failed_background_prefetch_clears_pending_and_recovers(self):
        from concurrent.futures import Future

        current = Stream()
        backend = SimpleNamespace(
            Stream=Stream,
            Event=Event,
            current_stream=lambda d: current,
            stream=lambda s: contextlib.nullcontext(),
            device=lambda d: contextlib.nullcontext(),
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

        target = SimpleNamespace(epoch=2)
        with patch.object(torch, "npu", backend, create=True):
            manager = Transfers(0, [target], rotate_slots=True)
            manager.pool = StubPool()
            failed = Future()
            failed.set_exception(RuntimeError("simulated prefetch error"))
            manager.pending = failed
            with self.assertLogs(
                "sglang.srt.hardware_backend.npu.moe.paged_transfer", level="WARNING"
            ):
                manager.predict_next(torch.zeros((1, 2)), None, target)
            self.assertIsNot(manager.pending, failed)
            self.assertEqual(len(submitted), 1)
            failed2 = Future()
            failed2.set_exception(RuntimeError("simulated snapshot error"))
            manager.pending = failed2
            with self.assertLogs(
                "sglang.srt.hardware_backend.npu.moe.paged_transfer", level="WARNING"
            ):
                self.assertTrue(manager._reap_pending(wait=True))
            self.assertIsNone(manager.pending)


if __name__ == "__main__":
    unittest.main()
