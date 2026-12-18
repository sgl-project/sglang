"""CPU unit tests for the Ascend expert offload package: cache/eviction, predictor,
device-budget policies, transfer event/stream safety with a fake stream API, and the
method's host-store / device-slot setup."""

import contextlib
import unittest
from typing import List, Tuple
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.moe.expert_offload.budget import (
    BudgetRequest,
    EqualShareBudget,
    HeatWeightedBudget,
    MultiDeviceCoordinator,
)
from sglang.srt.layers.moe.expert_offload.cache import PagedExpertCache
from sglang.srt.layers.moe.expert_offload.manager import get_offload_manager
from sglang.srt.layers.moe.expert_offload.predictor import (
    NextLayerRouterPredictor,
    NoPrefetchPredictor,
    PredictContext,
    RouteHistoryPredictor,
    make_predictor,
    start_prediction,
)
from sglang.srt.layers.moe.expert_offload.transfer import TransferEngine
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeEvent:
    def __init__(self, timing: bool = False):
        self.timing = timing
        self.completed = False
        self.recorded_on = None
        self.sync_calls = 0

    def record(self, stream):
        self.recorded_on = stream
        self.completed = False

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.completed = True

    def elapsed_time(self, other) -> float:
        return 5.0


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.waited_events: List[_FakeEvent] = []

    def wait_event(self, event):
        self.waited_events.append(event)


class _FakeStreamApi:
    def __init__(self):
        self.compute = _FakeStream("compute")
        self.created: List[_FakeStream] = []
        self.events: List[_FakeEvent] = []
        self.copies: List[Tuple[str, object]] = []
        self.sources: List[object] = []
        self.scope_stream = None

    def current_stream(self):
        return self.compute

    def new_stream(self):
        stream = _FakeStream(f"transfer{len(self.created)}")
        self.created.append(stream)
        return stream

    def new_event(self, *, timing: bool = False):
        event = _FakeEvent(timing=timing)
        self.events.append(event)
        return event

    @contextlib.contextmanager
    def stream_scope(self, stream):
        previous = self.scope_stream
        self.scope_stream = stream
        try:
            yield
        finally:
            self.scope_stream = previous

    def copy_many(self, pairs):
        for dst, src in pairs:
            self.copies.append((self.scope_stream.name, dst))
            self.sources.append(src)


def _tables(num_slots: int, num_experts: int = 8):
    host = {
        "a": torch.zeros(num_experts, 4, 2),
        "b": torch.zeros(num_experts, 2, 2),
    }
    device = {
        "a": torch.zeros(num_slots, 4, 2),
        "b": torch.zeros(num_slots, 2, 2),
    }
    return host, device


class TestPagedExpertCache(CustomTestCase):
    def test_lru_eviction(self):
        cache = PagedExpertCache(
            num_experts=8, num_resident=3, num_staging=3, page_bytes=100
        )
        self.assertEqual(cache.resident, {0: 0, 1: 1, 2: 2})
        # Experts inside a wave are processed in sorted order, so the LRU order after
        # touching 0, 1, 2 is 0, 1, 2.
        waves = cache.plan_step([2, 0, 1], step=0)
        self.assertEqual(len(waves), 1)
        wave = waves[0]
        self.assertEqual(wave.hits, (0, 1, 2))
        self.assertEqual(wave.loads, ())
        cache.finish_wave(wave)
        self.assertEqual(list(cache.resident), [0, 1, 2])
        # Step 1 touches 0 and 2 and adds 3: the LRU resident 1 is the eviction victim.
        waves = cache.plan_step([0, 2, 3], step=1)
        wave = waves[0]
        self.assertEqual(wave.hits, (0, 2))
        self.assertEqual(wave.misses, (3,))
        self.assertEqual(wave.evicted, (1,))
        self.assertEqual(len(wave.loads), 1)
        self.assertEqual(
            [src for src, _ in wave.promotions], [slot for _, slot in wave.loads]
        )
        cache.finish_wave(wave)
        # Step 2 needs three new experts: the remaining residents are evicted LRU first.
        waves = cache.plan_step([4, 5, 6], step=2)
        wave = waves[0]
        self.assertEqual(wave.misses, (4, 5, 6))
        self.assertEqual(wave.evicted, (0, 2, 3))
        self.assertEqual(len(wave.loads), 3)
        self.assertEqual(
            [src for src, _ in wave.promotions], [slot for _, slot in wave.loads]
        )
        self.assertEqual(cache.metrics()["device_bytes"], 6 * 100)

    def test_staging_slots_reclaimed_across_steps(self):
        """A promotion frees its staging slot; otherwise repeated cold experts exhaust
        the staging pool and the next wave fails with no free staging slot."""
        cache = PagedExpertCache(
            num_experts=8, num_resident=2, num_staging=1, page_bytes=16
        )
        for step in range(12):
            experts = [step % 8, (step + 3) % 8]
            for wave in cache.plan_step(experts, step=step):
                cache.finish_wave(wave)
        # Step 0 hits expert 0 once; every later step has two cold experts.
        self.assertEqual(cache.metrics()["demand_misses"], 1 + 2 * 11)
        self.assertEqual(cache.staging, {})

    def test_staged_hit_promoted_without_h2d(self):
        cache = PagedExpertCache(
            num_experts=8, num_resident=2, num_staging=2, page_bytes=64
        )
        plan = cache.plan_prefetch([6, 7], max_pages=2)
        self.assertEqual(len(plan.loads), 2)
        self.assertEqual(cache.metrics()["prefetch_pages"], 2)
        waves = cache.plan_step([6, 7], step=0)
        wave = waves[0]
        self.assertEqual(wave.staged, (6, 7))
        self.assertEqual(wave.misses, ())
        self.assertEqual(wave.loads, ())
        self.assertEqual(len(wave.promotions), 2)
        self.assertEqual(len(wave.slots), 2)
        metrics = cache.metrics()
        self.assertEqual(metrics["useful_prefetches"], 2)
        self.assertEqual(metrics["useless_prefetches"], 0)
        self.assertEqual(metrics["prefetch_accuracy"], 1.0)
        self.assertEqual(metrics["cache_hit_rate"], 1.0)
        self.assertEqual(metrics["demand_h2d_bytes"], 0)
        self.assertEqual(metrics["prefetch_h2d_bytes"], 128)
        self.assertEqual(metrics["d2d_bytes"], 128)

    def test_useless_prefetch_evicted_by_demand_miss(self):
        cache = PagedExpertCache(
            num_experts=8, num_resident=2, num_staging=1, page_bytes=16
        )
        cache.plan_prefetch([4], max_pages=1)
        self.assertIn(4, cache.staging)
        waves = cache.plan_step([5], step=0)
        wave = waves[0]
        self.assertEqual(wave.misses, (5,))
        metrics = cache.metrics()
        self.assertEqual(metrics["useless_prefetches"], 1)
        self.assertEqual(metrics["prefetch_accuracy"], 0.0)
        self.assertEqual(len(wave.loads), 1)

    def test_prefetch_skips_resident_and_evicts_oldest_staged(self):
        cache = PagedExpertCache(
            num_experts=8, num_resident=3, num_staging=2, page_bytes=16
        )
        wave = cache.plan_step([0, 1, 2], step=0)[0]
        cache.finish_wave(wave)
        plan = cache.plan_prefetch([0, 1, 3, 3, 4, 5], max_pages=2)
        self.assertEqual([e for e, _ in plan.loads], [3, 4])
        plan = cache.plan_prefetch([6], max_pages=1)
        # Staging is full of unused prefetches: the oldest (3) makes room.
        self.assertEqual(plan.evicted, (3,))
        self.assertEqual(cache.metrics()["useless_prefetches"], 1)

    def test_multi_wave_split_is_cache_independent(self):
        # Sorted expert order is also how a step's waves are partitioned, so a cache
        # holding prefetched pages produces the same wave membership as a cold cache.
        cold = PagedExpertCache(
            num_experts=8, num_resident=3, num_staging=2, page_bytes=8
        )
        warm = PagedExpertCache(
            num_experts=8, num_resident=3, num_staging=2, page_bytes=8
        )
        warm.plan_prefetch([5], max_pages=1)
        experts = [7, 5, 0, 1, 6]
        cold_waves = cold.plan_step(experts, step=0)
        warm_waves = warm.plan_step(experts, step=0)
        self.assertEqual(
            [wave.experts for wave in cold_waves],
            [wave.experts for wave in warm_waves],
        )
        cache = PagedExpertCache(
            num_experts=8, num_resident=3, num_staging=2, page_bytes=8
        )
        waves = cache.plan_step([5, 0, 6, 1, 7], step=0)
        self.assertEqual(len(waves), 3)
        # Experts are split in sorted order, two per wave to fit the staging slots.
        self.assertEqual(waves[0].experts, (0, 1))
        self.assertEqual(waves[0].hits, (0, 1))
        self.assertEqual(waves[1].experts, (5, 6))
        self.assertEqual(waves[1].misses, (5, 6))
        self.assertEqual(waves[2].experts, (7,))
        # A later wave does not reuse a staging slot promoted inside the same wave, but
        # slots freed by earlier waves are available to later ones.
        self.assertEqual(
            [src for src, _ in waves[1].promotions],
            [slot for _, slot in waves[1].loads],
        )
        self.assertEqual(len(waves[2].loads), 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            PagedExpertCache(
                num_experts=4, num_resident=0, num_staging=1, page_bytes=1
            )
        with self.assertRaises(ValueError):
            PagedExpertCache(
                num_experts=4,
                num_resident=3,
                num_staging=2,
                page_bytes=10,
                budget_bytes=40,
            )
        with self.assertRaises(ValueError):
            PagedExpertCache(
                num_experts=4, num_resident=2, num_staging=1, page_bytes=1
            ).plan_step([4], step=0)
        # A budget exactly equal to the table size is accepted.
        cache = PagedExpertCache(
            num_experts=4,
            num_resident=2,
            num_staging=1,
            page_bytes=10,
            budget_bytes=30,
        )
        self.assertEqual(cache.device_bytes, 30)


class TestPredictors(CustomTestCase):
    def test_next_layer_router_matches_reference(self):
        torch.manual_seed(0)
        weights = {2: torch.randn(8, 16), 3: None}
        predictor = NextLayerRouterPredictor(lambda layer_id: weights.get(layer_id))
        hidden = torch.randn(5, 16)
        topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2]])
        ctx = PredictContext(
            layer_id=1, hidden_states=hidden, topk_ids=topk_ids, top_k=2
        )
        prediction = predictor.predict(ctx)
        logits = hidden @ weights[2].t()
        probs = torch.softmax(logits.float(), dim=-1)
        top = torch.topk(probs, k=2, dim=-1)
        expected = set(top.indices.reshape(-1).tolist())
        self.assertEqual(prediction.layer_id, 2)
        self.assertEqual(set(prediction.experts), expected)
        # Experts are ranked by descending summed predicted probability, so a
        # capacity-limited prefetch keeps the most likely pages.
        scores = torch.zeros(weights[2].shape[0])
        scores.scatter_add_(0, top.indices.reshape(-1), top.values.reshape(-1))
        expected_order = tuple(
            e for e in torch.argsort(scores, descending=True).tolist() if scores[e] > 0
        )
        self.assertEqual(prediction.experts, expected_order)
        # Unknown next-layer weight: no prediction.
        ctx_unknown = PredictContext(layer_id=2, hidden_states=hidden, top_k=2)
        self.assertIsNone(predictor.predict(ctx_unknown))
        # Async start on CPU falls back to the same synchronous result.
        handle = start_prediction(predictor, ctx)
        self.assertEqual(handle.result(), prediction)

    def test_history_and_none(self):
        topk_ids = torch.tensor([[3, 1], [1, 0]])
        history = RouteHistoryPredictor()
        ctx = PredictContext(
            layer_id=0, hidden_states=None, topk_ids=topk_ids, top_k=2
        )
        prediction = history.predict(ctx)
        self.assertEqual(prediction.experts, (0, 1, 3))
        self.assertEqual(prediction.layer_id, 1)
        none_predictor = NoPrefetchPredictor()
        self.assertIsNone(none_predictor.predict(ctx))
        self.assertIsInstance(
            make_predictor("route_history", lambda _: None), RouteHistoryPredictor
        )
        self.assertIsInstance(
            make_predictor("none", lambda _: None), NoPrefetchPredictor
        )
        self.assertIsInstance(
            make_predictor("next_layer", lambda _: None), NextLayerRouterPredictor
        )
        with self.assertRaises(ValueError):
            make_predictor("bogus", lambda _: None)


class _FakeOffloadLayer:
    def __init__(self):
        self.closed = False

    def shutdown(self) -> None:
        self.closed = True


class TestManager(CustomTestCase):
    def test_shutdown_releases_predictor_and_layers(self):
        # Manager shutdown must release the predictor's event and every layer, so
        # a server restart does not leak streams or stale layer state.
        manager = get_offload_manager()
        manager.reset()
        try:
            predictor = manager.predictor()
            predictor._done_event = object()
            predictor._logits_cpu = object()
            layer = _FakeOffloadLayer()
            manager.register_layer(1, layer)
            manager.shutdown()
            self.assertIsNone(predictor._done_event)
            self.assertIsNone(predictor._logits_cpu)
            self.assertTrue(layer.closed)
            self.assertIsNone(manager.layer_offload(1))
        finally:
            manager.reset()


class TestBudget(CustomTestCase):
    def _request(self, **overrides):
        values = dict(
            device=0,
            num_layers=4,
            page_bytes=100,
            num_staging=2,
            total_budget_bytes=400 * 10,
            min_resident=1,
            layer_heat=(),
            device_load=0.0,
        )
        values.update(overrides)
        return BudgetRequest(**values)

    def test_equal_share(self):
        request = self._request()
        # 40 pages total - 8 staging pages = 32 resident pages / 4 layers = 8.
        self.assertEqual(EqualShareBudget().allocate(request), (8, 8, 8, 8))
        with self.assertRaises(ValueError):
            EqualShareBudget().allocate(
                self._request(total_budget_bytes=4 * 2 * 100 + 3 * 100)
            )

    def test_heat_weighted(self):
        # 43 pages - 8 staging = 35 resident: equal base 8 each leaves 3 spare pages.
        request = self._request(
            total_budget_bytes=4300, layer_heat=(1.0, 3.0, 1.0, 0.0)
        )
        slots = HeatWeightedBudget().allocate(request)
        self.assertEqual(sum(slots), 35)
        self.assertGreater(slots[1], slots[0])
        self.assertGreaterEqual(slots[0], 8)
        self.assertEqual(slots[2:], (8, 8))
        # Without heat it reduces to the equal share.
        self.assertEqual(
            HeatWeightedBudget().allocate(self._request()),
            EqualShareBudget().allocate(self._request()),
        )

    def test_multi_device_coordinator(self):
        delivered: List[Tuple[int, int, int]] = []
        coordinator = MultiDeviceCoordinator(policy=HeatWeightedBudget())

        def record(device):
            def callback(layer_id, num_resident):
                delivered.append((device, layer_id, num_resident))

            return callback

        coordinator.register(0, record(0))
        coordinator.register(1, record(1))
        req0 = self._request(device=0, layer_heat=(1.0, 3.0, 1.0, 0.0))
        req1 = self._request(device=1)
        heat = {0: (0.0, 0.0, 0.0, 1.0), 1: (1.0, 1.0, 1.0, 1.0)}
        load = {0: 0.5, 1: 0.9}
        result = coordinator.rebalance([req0, req1], heat, load)
        self.assertEqual(sum(result[0]), 32)
        self.assertEqual(sum(result[1]), 32)
        device0 = [entry for entry in delivered if entry[0] == 0]
        self.assertEqual(len(device0), 4)
        self.assertEqual(device0[-1][2], max(slot for _, _, slot in device0))
        # An unchanged rebalance delivers nothing new.
        before = len(delivered)
        coordinator.rebalance([req0, req1], heat, load)
        self.assertEqual(len(delivered), before)


class TestTransferEngine(CustomTestCase):
    def _engine(self, api, wait_sample=64, num_slots=4):
        host, device = _tables(num_slots)
        return TransferEngine(
            host_tables=host,
            device_tables=device,
            api=api,
            wait_sample=wait_sample,
        )

    def test_h2d_and_wait_ordering(self):
        api = _FakeStreamApi()
        engine = self._engine(api)
        engine.h2d_async([(0, 2), (1, 3)])
        self.assertEqual(len(api.created), 2)
        self.assertEqual([stream for stream, _ in api.copies], ["transfer0"] * 4)
        self.assertEqual(engine.metrics()["h2d_pages"], 2)
        # page_bytes sums both tables: (4*2 + 2*2) * 4 bytes = 48.
        self.assertEqual(engine.metrics()["h2d_bytes"], 96)
        self.assertEqual(engine.metrics()["num_events"], 2)
        engine.wait_compute([2, 3])
        self.assertEqual(len(api.compute.waited_events), 2)
        engine.wait_compute([0])
        self.assertEqual(len(api.compute.waited_events), 2)

    def test_no_event_reuse_before_completion(self):
        api = _FakeStreamApi()
        engine = self._engine(api)
        engine.h2d_async([(0, 2)])
        first_event = engine._active[2].event
        # Overwrite the same slot while its transfer event is still in flight: the new
        # transfer must wait on the old event and use a different event object.
        engine.h2d_async([(1, 2)])
        h2d = api.created[0]
        self.assertIn(first_event, h2d.waited_events)
        second_event = engine._active[2].event
        self.assertIsNot(second_event, first_event)
        self.assertFalse(first_event.completed)
        # Complete both events; later writes reuse the pooled events without growing.
        first_event.completed = True
        second_event.completed = True
        count = engine.num_events()
        for _ in range(5):
            engine.h2d_async([(0, 2)])
            engine._active[2].event.completed = True
        self.assertEqual(engine.num_events(), count)

    def test_compute_done_blocks_next_write(self):
        api = _FakeStreamApi()
        engine = self._engine(api)
        engine.h2d_async([(0, 2)])
        engine.mark_compute_done([2])
        compute_event = engine._active[2].event
        self.assertEqual(compute_event.recorded_on, api.compute)
        engine.h2d_async([(1, 2)])
        self.assertIn(compute_event, api.created[0].waited_events)
        # The compute stream waits on the new transfer write, never on its own event.
        api.compute.waited_events.clear()
        engine.wait_compute([2])
        self.assertEqual(len(api.compute.waited_events), 1)
        self.assertIsNot(api.compute.waited_events[0], compute_event)

    def test_d2d_waits_on_h2d_and_compute(self):
        api = _FakeStreamApi()
        engine = self._engine(api)
        engine.mark_compute_done([3])
        compute_event = engine._active[3].event
        engine.h2d_async([(0, 2)])
        h2d_event = engine._active[2].event
        engine.d2d_async([(2, 3)])
        d2d = api.created[1]
        self.assertIn(h2d_event, d2d.waited_events)
        self.assertIn(compute_event, d2d.waited_events)
        src_event = engine._active[2].event
        dst_event = engine._active[3].event
        self.assertEqual(src_event.recorded_on, d2d)
        self.assertEqual(dst_event.recorded_on, d2d)
        self.assertIsNot(src_event, h2d_event)
        engine.wait_compute([3])
        self.assertIn(dst_event, api.compute.waited_events)
        self.assertEqual(engine.metrics()["d2d_pages"], 1)

    def test_wait_sampling_never_synchronizes(self):
        api = _FakeStreamApi()
        engine = self._engine(api, wait_sample=2)
        engine.h2d_async([(0, 2)])
        engine.wait_compute([2])
        engine.wait_compute([2])
        self.assertEqual(sum(event.sync_calls for event in api.events), 0)
        timing_events = [event for event in api.events if event.timing]
        self.assertEqual(len(timing_events), 2)
        timing_events[1].completed = True
        engine.wait_compute([2])
        metrics = engine.metrics()
        self.assertEqual(metrics["sampled_waits"], 1)
        self.assertEqual(metrics["exposed_wait_ms"], 5.0)
        self.assertEqual(metrics["wait_calls"], 3)
        self.assertEqual(sum(event.sync_calls for event in api.events), 0)

    def test_wait_sampling_keeps_inflight_timing(self):
        # An undrained sample must not be overwritten by a later sampled wait: its
        # timing pair would be lost and exposed_wait_ms would undercount.
        api = _FakeStreamApi()
        engine = self._engine(api, wait_sample=1)
        engine.h2d_async([(0, 2)])
        engine.wait_compute([2])
        first_timing = [event for event in api.events if event.timing]
        self.assertEqual(len(first_timing), 2)
        engine.wait_compute([2])
        self.assertEqual(len([event for event in api.events if event.timing]), 2)
        first_timing[1].completed = True
        engine.wait_compute([2])
        self.assertEqual(engine.metrics()["sampled_waits"], 1)
        self.assertEqual(engine.metrics()["exposed_wait_ms"], 5.0)

    def test_close_releases_streams(self):
        api = _FakeStreamApi()
        engine = self._engine(api)
        engine.ensure_streams()
        engine.ensure_streams()
        self.assertEqual(len(api.created), 2)
        engine.close()
        self.assertTrue(engine.closed)
        self.assertIsNone(engine._h2d_stream)
        self.assertIsNone(engine._d2d_stream)
        engine.h2d_async([(0, 1)])
        # A closed engine lazily opens fresh streams if called again.
        self.assertEqual(len(api.created), 4)


def _npu_method():
    # The method module imports the MoE dispatch and quantization layers, which the
    # cache, predictor and transfer cases do not need; the cases using it import it.
    from sglang.srt.layers.moe.expert_offload import npu_method

    return npu_method


class TestInitialResidentLoad(CustomTestCase):
    """A fresh cache counts experts 0..K-1 as resident. Their pages must reach the
    device when the layer first runs, not inside process_weights_after_loading: sharded
    loaders call that hook before the checkpoint fills the host store, so a copy issued
    there leaves the slots holding uninitialized weights for the rest of the run."""

    def setUp(self):
        get_offload_manager().reset()

    def tearDown(self):
        get_offload_manager().reset()

    @staticmethod
    def _unloaded_layer(num_experts=4):
        # The host store a loader hands to the hook: allocated, not yet written.
        nm = _npu_method()
        layer = nn.Module()
        layer.layer_id = 0
        layer.top_k = 2
        for name, shape in (
            ("w13_weight", (num_experts, 2, 2)),
            ("w2_weight", (num_experts, 2, 1)),
        ):
            layer.register_parameter(
                name,
                nn.Parameter(torch.full(shape, float("nan")), requires_grad=False),
            )
        method = nm.NpuExpertOffloadMoEMethod()
        method.num_experts = num_experts
        return method, layer

    @staticmethod
    def _post_load(method, layer, api):
        # The hook sizes and allocates on the NPU; a CPU test substitutes the device,
        # the pinned host store and the stream API.
        nm = _npu_method()

        def engine_with_fake_api(**kwargs):
            return TransferEngine(**kwargs, api=api)

        with (
            patch.object(nm, "_requested_num_resident", return_value=2),
            patch.object(nm, "_current_npu_device", return_value=torch.device("cpu")),
            patch.object(nm, "_pin", new=lambda tensor: tensor),
            patch.object(nm, "TransferEngine", new=engine_with_fake_api),
        ):
            method.process_weights_after_loading(layer)

    def test_resident_pages_are_copied_from_the_loaded_host_store(self):
        api = _FakeStreamApi()
        method, layer = self._unloaded_layer()
        self._post_load(method, layer, api)
        self.assertEqual(method.cache.resident, {0: 0, 1: 1})
        # Nothing was copied while the host store still held uninitialized memory.
        self.assertEqual(api.copies, [])
        # A sharded loader writes the checkpoint into the host store after the hook.
        w13 = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2)
        w2 = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1)
        layer.w13_weight.data.copy_(w13)
        layer.w2_weight.data.copy_(w2)
        method._load_initial_residents()
        self.assertEqual(
            [(stream, dst.data_ptr()) for stream, dst in api.copies],
            [
                ("transfer0", method.device_tables[name][slot].data_ptr())
                for slot in (0, 1)
                for name in ("w13", "w2")
            ],
        )
        self.assertEqual(len(api.sources), 4)
        tables = {"w13": w13, "w2": w2}
        for src, (name, expert) in zip(
            api.sources, (("w13", 0), ("w2", 0), ("w13", 1), ("w2", 1))
        ):
            self.assertTrue(torch.equal(src, tables[name][expert]))

    def test_resident_pages_are_copied_once_per_load(self):
        api = _FakeStreamApi()
        method, layer = self._unloaded_layer()
        self._post_load(method, layer, api)
        method._load_initial_residents()
        method._load_initial_residents()
        self.assertEqual(len(api.copies), 4)
        # A reload runs the hook again on the new weights, which arms a fresh copy.
        w13 = torch.randn(4, 2, 2)
        w2 = torch.randn(4, 2, 1)
        layer.w13_weight.data.copy_(w13)
        layer.w2_weight.data.copy_(w2)
        self._post_load(method, layer, api)
        self.assertEqual(len(api.copies), 4)
        api.sources.clear()
        method._load_initial_residents()
        self.assertEqual(len(api.copies), 8)
        tables = {"w13": w13, "w2": w2}
        for src, (name, expert) in zip(
            api.sources, (("w13", 0), ("w2", 0), ("w13", 1), ("w2", 1))
        ):
            self.assertTrue(torch.equal(src, tables[name][expert]))


if __name__ == "__main__":
    unittest.main()
