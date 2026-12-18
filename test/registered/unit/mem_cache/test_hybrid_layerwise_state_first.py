"""Unit tests for state-first layer-wise restore with independent part barriers."""

import threading
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from sglang.srt.managers.cache_controller import LayerDoneCounter, LayerLoadingEvent
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.kv.decl import KV_PART, STATE_PART
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _PoolRangePlan,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    OffsetLayerCounter,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _make_hybrid_router(kv_layers, mamba_layers, counter) -> KVLayerRouter:
    pool = SimpleNamespace(start_layer=0, layer_transfer_counter=counter)
    router = KVLayerRouter.from_layer_maps(
        pool, [("full", object(), {lid: i for i, lid in enumerate(kv_layers)})]
    )
    router.bind_part(
        sub_pool="mamba",
        part=STATE_PART,
        view=object(),
        indices={lid: i for i, lid in enumerate(mamba_layers)},
    )
    router.load_parts_layer_wise()
    return router


class _FakePool:
    def __init__(self, layers):
        self.layers = set(layers)

    def prepare_locations(self, host_indices):
        return list(host_indices)

    def get_prepared_layers_range_meta(self, locations, layers):
        hit = [layer for layer in layers if layer in self.layers]
        if not hit:
            return None
        ptrs = [[(row, layer) for layer in hit] for row in locations]
        sizes = [[8] * len(hit) for _ in locations]
        offsets = [[layer * 8 for layer in hit] for _ in locations]
        return ptrs, sizes, offsets


class _FakeMooncakeStore:
    def __init__(
        self, *, block_kv: threading.Event | None = None, fail_prefix: str | None = None
    ):
        self.block_kv = block_kv
        self.fail_prefix = fail_prefix
        self.calls: list[tuple[str, list[int]]] = []
        self.lock = threading.Lock()
        self.session_ended = False

    def batch_get_session_start(self, keys):
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        self.session_ended = True
        return [0] * len(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        prefix = "mb" if keys[0].startswith("mb") else "kv"
        if prefix == "kv" and self.block_kv is not None:
            self.block_kv.wait(timeout=5.0)
        with self.lock:
            self.calls.append((prefix, [off // 8 for off in offsets[0]]))
        if self.fail_prefix == prefix:
            return [-1] * len(keys)
        return [sum(item) for item in sizes]


def _make_mooncake_linker(
    store,
    *,
    num_layers=8,
    kv_layers=(3, 7),
    mb_layers=(0, 1, 2, 4, 5, 6),
    group=1,
    on_layer_ready=None,
    staging=None,
):
    linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    linker.num_layers = num_layers
    linker.load_layer_group = group
    linker.load_threads = 2
    linker.staging = staging
    linker.load_io_executor = ThreadPoolExecutor(max_workers=2)
    linker.pools = {
        PoolName.KV: _FakePool(kv_layers),
        PoolName.MAMBA: _FakePool(mb_layers),
    }
    linker.storage = SimpleNamespace(
        store=store,
        _get_hybrid_page_component_keys=lambda keys, _t: (list(keys), None),
        _tag_keys=lambda keys: list(keys),
    )
    linker.layer_done_counter = LayerWiseLoadCounter(
        num_layers, on_layer_ready=on_layer_ready, part_names=(STATE_PART,)
    )
    return linker


class TestHybridLayerWiseStateFirst(CustomTestCase):
    def test_counter_part_barrier_skips_on_layer_ready(self) -> None:
        ready_calls = []
        counter = LayerWiseLoadCounter(
            8,
            on_layer_ready=lambda idx, th: ready_calls.append((idx, th)),
            part_names=(STATE_PART,),
        )
        router = _make_hybrid_router((3, 7), (0, 1, 2, 4, 5, 6), counter)
        idx = counter.update_producer()
        counter.set_consumer(idx)

        counter.complete_part(idx, STATE_PART)
        router.wait_for_part(STATE_PART)
        router.read(0, STATE_PART)
        self.assertEqual(ready_calls, [])

        for layer in range(8):
            counter.complete(idx, layer)
        router.read(3, KV_PART)
        self.assertEqual(ready_calls, [(idx, 3)])
        self.assertTrue(counter.finish(idx))

    def test_offset_counter_and_legacy_counter_fallback(self) -> None:
        base = LayerWiseLoadCounter(4, part_names=(STATE_PART,))
        wrapped = OffsetLayerCounter(base, offset=2)
        idx = base.update_producer()
        base.set_consumer(idx)
        base.complete_part(idx, STATE_PART)
        self.assertTrue(wrapped.wait_part(STATE_PART))
        self.assertFalse(wrapped.wait_part("unregistered"))
        for layer in range(4):
            base.complete(idx, layer)
        self.assertTrue(base.finish(idx))

        waits = []
        legacy = SimpleNamespace(wait_until=waits.append)
        router = _make_hybrid_router((3, 7), (0, 1, 2, 4, 5, 6), legacy)
        router.wait_for_part(STATE_PART)
        self.assertEqual(waits, [6])

    def test_mooncake_state_first_unblocks_before_kv_group1_and_group4(self) -> None:
        for group in (1, 4):
            with self.subTest(group=group):
                kv_gate = threading.Event()
                store = _FakeMooncakeStore(block_kv=kv_gate)
                linker = _make_mooncake_linker(store, group=group)
                try:
                    router = _make_hybrid_router(
                        (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
                    )
                    idx = linker.layer_done_counter.update_producer()
                    linker.layer_done_counter.set_consumer(idx)
                    transfers = [
                        [
                            PoolTransfer(
                                name=PoolName.KV, keys=["kv0"], host_indices=[0]
                            ),
                            PoolTransfer(
                                name=PoolName.MAMBA, keys=["mb0"], host_indices=[0]
                            ),
                        ]
                    ]
                    th = threading.Thread(
                        target=linker.load_layer_wise, args=(idx, transfers, None)
                    )
                    th.start()
                    router.wait_for_part(STATE_PART)
                    router.read(0, STATE_PART)
                    with store.lock:
                        self.assertEqual(store.calls, [("mb", [0, 1, 2, 4, 5, 6])])
                    kv_gate.set()
                    th.join(timeout=5.0)
                    self.assertTrue(linker.layer_done_counter.finish(idx))
                    self.assertTrue(store.session_ended)
                    self.assertEqual(store.calls[0][0], "mb")
                    self.assertTrue(all(tag == "kv" for tag, _ in store.calls[1:]))
                finally:
                    kv_gate.set()
                    linker.load_io_executor.shutdown(wait=True)

    def test_mooncake_kv_only_partial_load_completes_state_part(self) -> None:
        store = _FakeMooncakeStore()
        linker = _make_mooncake_linker(store, group=4)
        try:
            router = _make_hybrid_router(
                (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
            )
            idx = linker.layer_done_counter.update_producer()
            linker.layer_done_counter.set_consumer(idx)
            transfers = [
                [PoolTransfer(name=PoolName.KV, keys=["kv0"], host_indices=[0])]
            ]
            linker.load_layer_wise(idx, transfers, None)
            router.wait_for_part(STATE_PART)
            self.assertTrue(linker.layer_done_counter.finish(idx))
        finally:
            linker.load_io_executor.shutdown(wait=True)

    def test_mooncake_mamba_failure_wakes_waiter_and_reports_false(self) -> None:
        store = _FakeMooncakeStore(fail_prefix="mb")
        linker = _make_mooncake_linker(store, group=1)
        try:
            router = _make_hybrid_router(
                (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
            )
            idx = linker.layer_done_counter.update_producer()
            linker.layer_done_counter.set_consumer(idx)
            transfers = [
                [
                    PoolTransfer(name=PoolName.KV, keys=["kv0"], host_indices=[0]),
                    PoolTransfer(name=PoolName.MAMBA, keys=["mb0"], host_indices=[0]),
                ]
            ]
            linker.load_layer_wise(idx, transfers, None)
            router.wait_for_part(STATE_PART)
            self.assertFalse(linker.layer_done_counter.finish(idx))
            self.assertEqual([tag for tag, _ in store.calls], ["mb"])
            self.assertTrue(store.session_ended)
        finally:
            linker.load_io_executor.shutdown(wait=True)

    def test_mooncake_staged_load_completes_all_parts(self) -> None:
        store = _FakeMooncakeStore()
        linker = _make_mooncake_linker(store, staging=object())
        staged_called = []
        linker._load_staged = lambda batches: staged_called.append(set(batches))
        try:
            router = _make_hybrid_router(
                (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
            )
            idx = linker.layer_done_counter.update_producer()
            linker.layer_done_counter.set_consumer(idx)
            transfers = [
                [
                    PoolTransfer(name=PoolName.KV, keys=["kv0"], host_indices=[0]),
                    PoolTransfer(name=PoolName.MAMBA, keys=["mb0"], host_indices=[0]),
                ]
            ]
            linker.load_layer_wise(idx, transfers, None)
            router.wait_for_part(STATE_PART)
            self.assertTrue(linker.layer_done_counter.finish(idx))
            self.assertEqual(staged_called, [{PoolName.KV, PoolName.MAMBA}])
        finally:
            linker.load_io_executor.shutdown(wait=True)

    def test_umbp_state_first_batches_mamba_before_kv(self) -> None:
        kv_gate = threading.Event()
        calls = []

        class _Client:
            def batch_get_ranges_into_ptr(self, keys, ptrs, sizes, offsets):
                tag = "mb" if keys[0].startswith("mb") else "kv"
                if tag == "kv":
                    kv_gate.wait(timeout=5.0)
                calls.append((tag, [off // 8 for off in offsets[0]]))
                return [True] * len(keys)

        linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
        linker.num_layers = 8
        linker.layer_group = 4
        linker.pools = {
            PoolName.KV: SimpleNamespace(packed=True),
            PoolName.MAMBA: SimpleNamespace(packed=True),
        }
        linker.pool_layers = {
            PoolName.KV: [3, 7],
            PoolName.MAMBA: [0, 1, 2, 4, 5, 6],
        }
        linker.storage = SimpleNamespace(client=_Client())
        linker._range_items = lambda plan, layers: [
            [(100, 8, 8, lid * 8)]
            for lid in layers
            if lid in linker.pool_layers[plan.name]
        ]
        linker.layer_done_counter = LayerWiseLoadCounter(8, part_names=(STATE_PART,))
        router = _make_hybrid_router(
            (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
        )
        plans = [
            _PoolRangePlan(
                name=PoolName.KV, keys=["kv0"], locations=[0], entries_per_page=1
            ),
            _PoolRangePlan(
                name=PoolName.MAMBA, keys=["mb0"], locations=[0], entries_per_page=1
            ),
        ]
        idx = linker.layer_done_counter.update_producer()
        linker.layer_done_counter.set_consumer(idx)
        th = threading.Thread(
            target=linker._run_layer_wise_batch,
            args=(idx, plans, SimpleNamespace(synchronize=lambda: None)),
        )
        th.start()
        try:
            router.wait_for_part(STATE_PART)
            router.read(0, STATE_PART)
            self.assertEqual(calls, [("mb", [0, 1, 2, 4, 5, 6])])
        finally:
            kv_gate.set()
            th.join(timeout=5.0)
        self.assertTrue(linker.layer_done_counter.finish(idx))
        self.assertEqual(calls[1:], [("kv", [3]), ("kv", [7])])

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA device")
    def test_l2_transfer_orders_state_before_kv_and_trailing_finish_event(self) -> None:
        order = []

        class _Pool:
            def __init__(self, tag: str, layer_num: int):
                self.tag = tag
                self.layer_num = layer_num
                self.can_use_write_back_jit = False

            def prepare_transfer_indices(self, h, d, io_backend):
                return h, d

            def load_to_device_per_layer_physical(
                self, dev, h, d, local_layer_id, io_backend, is_draft=False
            ):
                order.append((self.tag, local_layer_id, is_draft))

        # Last layer (L5) is Mamba to verify explicit finish_event covers trailing KV.
        kv_map = {0: 0, 3: 1, 4: 2}
        mb_map = {1: 0, 2: 1, 5: 2}
        counter = LayerDoneCounter(6, part_names=(STATE_PART,))
        idx = counter.update_producer()
        ev = counter.events[idx]
        ev.start_event.record()
        idx_t = torch.arange(2, dtype=torch.int64)
        engine = L2TransferEngine(io_backend="direct")
        transfers = [
            L2Transfer(_Pool("kv", 3), object(), idx_t, idx_t, layer_mapper=kv_map.get),
            L2Transfer(
                _Pool("mb", 3),
                object(),
                idx_t,
                idx_t,
                layer_mapper=mb_map.get,
                part_name=STATE_PART,
            ),
            L2Transfer(
                _Pool("mb_draft", 1),
                object(),
                idx_t,
                idx_t,
                layer_mapper=lambda lid: 0 if lid == 0 else None,
                is_draft=True,
                part_name=STATE_PART,
            ),
        ]
        engine.submit_host_to_device(
            transfers,
            transfer_layer_id_max=6,
            start_event=ev.start_event,
            on_layer_done=ev.complete,
            on_part_done=lambda p: (
                order.append(("part_done", p, False)),
                ev.complete_part(p),
            ),
            part_names=(STATE_PART,),
            on_finish=lambda: (
                order.append(("finish", -1, False)),
                ev.complete_finish(),
            ),
        )
        ev.finish_event.synchronize()
        tags = [item[0] for item in order]
        part_done_pos = tags.index("part_done")
        self.assertTrue(all(t in ("mb", "mb_draft") for t in tags[:part_done_pos]))
        self.assertEqual(tags[part_done_pos + 1 : -1], ["kv", "kv", "kv"])
        self.assertEqual(tags[-1], "finish")
        self.assertIs(ev.finish_event, ev._finish_event)

        # Backwards compatibility: without complete_finish(), finish_event stays load_events[-1].
        legacy_ev = LayerLoadingEvent(4)
        self.assertIs(legacy_ev.finish_event, legacy_ev.load_events[-1])

        # KV-only load still emits on_part_done for registered STATE_PART.
        kv_only_parts = []
        engine.submit_host_to_device(
            [
                L2Transfer(
                    _Pool("kv", 3), object(), idx_t, idx_t, layer_mapper=kv_map.get
                )
            ],
            transfer_layer_id_max=6,
            on_part_done=kv_only_parts.append,
            part_names=(STATE_PART,),
        )
        self.assertEqual(kv_only_parts, [STATE_PART])

    def test_mooncake_splits_single_object_over_range_budget_and_handles_subslice_failure(
        self,
    ) -> None:
        from sglang.srt.mem_cache.storage.mooncake_store import (
            mooncake_direct_linker as mc_mod,
        )

        # Success case: 6 Mamba layers under MAX_RANGES_PER_READ=4 -> 2 sub-reads (4 + 2).
        store = _FakeMooncakeStore()
        linker = _make_mooncake_linker(store, group=4)
        try:
            with patch.object(mc_mod, "MAX_RANGES_PER_READ", 4):
                router = _make_hybrid_router(
                    (3, 7), (0, 1, 2, 4, 5, 6), linker.layer_done_counter
                )
                idx = linker.layer_done_counter.update_producer()
                linker.layer_done_counter.set_consumer(idx)
                transfers = [
                    [
                        PoolTransfer(name=PoolName.KV, keys=["kv0"], host_indices=[0]),
                        PoolTransfer(
                            name=PoolName.MAMBA, keys=["mb0"], host_indices=[0]
                        ),
                    ]
                ]
                linker.load_layer_wise(idx, transfers, None)
                router.wait_for_part(STATE_PART)
                self.assertTrue(linker.layer_done_counter.finish(idx))
                mb_calls = [layers for tag, layers in store.calls if tag == "mb"]
                self.assertTrue(all(len(c) <= 4 for c in mb_calls))
                self.assertEqual(sorted(sum(mb_calls, [])), [0, 1, 2, 4, 5, 6])
        finally:
            linker.load_io_executor.shutdown(wait=True)

        # Sub-slice failure wakes a consumer already registered on Future._condition.
        second_started = threading.Event()
        release = threading.Event()
        gate_timed_out = threading.Event()

        class _FailSecondSliceStore(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.mb_seen = 0

            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                tag = "mb" if keys[0].startswith("mb") else "kv"
                with self.lock:
                    self.calls.append((tag, [off // 8 for off in offsets[0]]))
                    if tag == "mb":
                        self.mb_seen += 1
                        cur = self.mb_seen
                    else:
                        cur = 0
                if tag == "mb" and cur == 2:
                    second_started.set()
                    if not release.wait(timeout=5.0):
                        gate_timed_out.set()
                        raise TimeoutError("mooncake test release gate timed out")
                    return [-1] * len(keys)
                return [sum(item) for item in sizes]

        fstore = _FailSecondSliceStore()
        flinker = _make_mooncake_linker(fstore, group=4)
        flinker.load_threads = 1
        waiter = None
        loader = None
        try:
            with patch.object(mc_mod, "MAX_RANGES_PER_READ", 4):
                counter = flinker.layer_done_counter
                router = _make_hybrid_router((3, 7), (0, 1, 2, 4, 5, 6), counter)
                idx = counter.update_producer()
                counter.set_consumer(idx)
                part_future = counter.part_futures[idx][STATE_PART]
                cond = part_future._condition
                entering_wait = threading.Event()
                orig_wait = cond.wait

                def _hook_wait(timeout=None):
                    entering_wait.set()
                    return orig_wait(timeout)

                cond.wait = _hook_wait
                woke = threading.Event()
                waiter = threading.Thread(
                    target=lambda: (router.wait_for_part(STATE_PART), woke.set())
                )
                waiter.start()
                self.assertTrue(entering_wait.wait(timeout=5.0))
                # Future.exception() calls cond.wait() while holding cond; acquiring
                # cond here guarantees orig_wait appended its waiter lock to
                # cond._waiters and released cond before entering waiter.acquire().
                with cond:
                    self.assertEqual(len(cond._waiters), 1)
                    self.assertFalse(part_future.done())
                loader = threading.Thread(
                    target=flinker.load_layer_wise,
                    args=(
                        idx,
                        [
                            [
                                PoolTransfer(
                                    name=PoolName.KV, keys=["kv0"], host_indices=[0]
                                ),
                                PoolTransfer(
                                    name=PoolName.MAMBA, keys=["mb0"], host_indices=[0]
                                ),
                            ]
                        ],
                        None,
                    ),
                )
                loader.start()
                self.assertTrue(second_started.wait(timeout=5.0))
                with cond:
                    self.assertEqual(len(cond._waiters), 1)
                    self.assertFalse(part_future.done())
                self.assertTrue(waiter.is_alive())
                self.assertFalse(woke.is_set())
                release.set()
                waiter.join(timeout=5.0)
                loader.join(timeout=5.0)
                self.assertFalse(gate_timed_out.is_set())
                self.assertFalse(waiter.is_alive())
                self.assertFalse(loader.is_alive())
                self.assertTrue(woke.is_set())
                self.assertTrue(part_future.done())
                exc = part_future.exception()
                self.assertIsInstance(exc, RuntimeError)
                self.assertIn("Mooncake range get failed", str(exc))
                self.assertIn("expected=[16]", str(exc))
                self.assertIn(idx, counter.blocked_seconds)
                self.assertFalse(counter.finish(idx))
                self.assertFalse(any(tag == "kv" for tag, _ in fstore.calls))
                self.assertTrue(fstore.session_ended)
        finally:
            release.set()
            if waiter is not None and waiter.is_alive():
                waiter.join(timeout=5.0)
            if loader is not None and loader.is_alive():
                loader.join(timeout=5.0)
            flinker.load_io_executor.shutdown(wait=True)

    def test_umbp_splits_single_object_over_range_budget_and_fails_on_subslice(
        self,
    ) -> None:
        from sglang.srt.mem_cache.storage.umbp import umbp_direct_linker as umbp_mod

        for fail_second in (False, True):
            with self.subTest(fail_second=fail_second):
                seen = []
                second_started = threading.Event()
                release = threading.Event()
                gate_timed_out = threading.Event()

                class _Client:
                    def batch_get_ranges_into_ptr(self, keys, ptrs, sizes, offsets):
                        tag = "mb" if keys[0].startswith("mb") else "kv"
                        self_layers = [off // 8 for off in offsets[0]]
                        seen.append((tag, self_layers))
                        if fail_second and tag == "mb" and len(seen) == 2:
                            second_started.set()
                            if not release.wait(timeout=5.0):
                                gate_timed_out.set()
                                raise TimeoutError("umbp test release gate timed out")
                            return [False] * len(keys)
                        return [True] * len(keys)

                linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
                linker.num_layers = 8
                linker.layer_group = 4
                linker.pools = {
                    PoolName.KV: SimpleNamespace(packed=True),
                    PoolName.MAMBA: SimpleNamespace(packed=True),
                }
                linker.pool_layers = {
                    PoolName.KV: [3, 7],
                    PoolName.MAMBA: [0, 1, 2, 4, 5, 6],
                }
                linker.storage = SimpleNamespace(client=_Client())
                linker._range_items = lambda plan, layers: [
                    [(100, 8, 8, lid * 8)]
                    for lid in layers
                    if lid in linker.pool_layers[plan.name]
                ]
                counter = LayerWiseLoadCounter(8, part_names=(STATE_PART,))
                linker.layer_done_counter = counter
                router = _make_hybrid_router((3, 7), (0, 1, 2, 4, 5, 6), counter)
                plans = [
                    _PoolRangePlan(
                        name=PoolName.KV,
                        keys=["kv0"],
                        locations=[0],
                        entries_per_page=1,
                    ),
                    _PoolRangePlan(
                        name=PoolName.MAMBA,
                        keys=["mb0"],
                        locations=[0],
                        entries_per_page=1,
                    ),
                ]
                idx = counter.update_producer()
                counter.set_consumer(idx)
                with patch.object(umbp_mod, "RANGES_PER_CALL", 4):
                    if not fail_second:
                        linker._run_layer_wise_batch(
                            idx, plans, SimpleNamespace(synchronize=lambda: None)
                        )
                        router.wait_for_part(STATE_PART)
                    else:
                        part_future = counter.part_futures[idx][STATE_PART]
                        cond = part_future._condition
                        entering_wait = threading.Event()
                        orig_wait = cond.wait

                        def _hook_wait(timeout=None):
                            entering_wait.set()
                            return orig_wait(timeout)

                        cond.wait = _hook_wait
                        woke = threading.Event()
                        waiter = threading.Thread(
                            target=lambda: (
                                router.wait_for_part(STATE_PART),
                                woke.set(),
                            )
                        )
                        loader = threading.Thread(
                            target=linker._run_layer_wise_batch,
                            args=(
                                idx,
                                plans,
                                SimpleNamespace(synchronize=lambda: None),
                            ),
                        )
                        try:
                            waiter.start()
                            self.assertTrue(entering_wait.wait(timeout=5.0))
                            with cond:
                                self.assertEqual(len(cond._waiters), 1)
                                self.assertFalse(part_future.done())
                            loader.start()
                            self.assertTrue(second_started.wait(timeout=5.0))
                            with cond:
                                self.assertEqual(len(cond._waiters), 1)
                                self.assertFalse(part_future.done())
                            self.assertTrue(waiter.is_alive())
                            self.assertFalse(woke.is_set())
                            release.set()
                            waiter.join(timeout=5.0)
                            loader.join(timeout=5.0)
                            self.assertFalse(gate_timed_out.is_set())
                            self.assertFalse(waiter.is_alive())
                            self.assertFalse(loader.is_alive())
                            self.assertTrue(woke.is_set())
                            self.assertTrue(part_future.done())
                            exc = part_future.exception()
                            self.assertIsInstance(exc, RuntimeError)
                            self.assertIn("UMBP get failed", str(exc))
                            self.assertIn(idx, counter.blocked_seconds)
                        finally:
                            release.set()
                            if waiter.is_alive():
                                waiter.join(timeout=5.0)
                            if loader.is_alive():
                                loader.join(timeout=5.0)
                ok = counter.finish(idx)
                mb_slices = [layers for tag, layers in seen if tag == "mb"]
                self.assertEqual(mb_slices, [[0, 1, 2, 4], [5, 6]])
                self.assertEqual(ok, not fail_second)
                if fail_second:
                    self.assertFalse(any(tag == "kv" for tag, _ in seen))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA device")
    def test_layer_done_counter_resets_explicit_finish_event_on_slot_reuse(
        self,
    ) -> None:
        counter = LayerDoneCounter(4, part_names=(STATE_PART,))
        idx0 = counter.update_producer()
        ev0 = counter.events[idx0]
        ev0.complete_finish()
        self.assertIs(ev0.finish_event, ev0._finish_event)
        ev0.finish_event.synchronize()
        for _ in range(counter.num_counters - 1):
            counter.update_producer()
        reused = counter.update_producer()
        self.assertEqual(reused, idx0)
        self.assertIs(
            counter.events[reused].finish_event, counter.events[reused].load_events[-1]
        )


if __name__ == "__main__":
    unittest.main()
