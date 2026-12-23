# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unified-memory HiCache on the real SWA allocator stack: physical reservations
and the moves they block, the transfer-done event waits, load-back admission,
and the write-policy switch check.

The pools are real CPU tensors. Stream waits are recorded by a stand-in for
the pool device module's `current_stream()` rather than executed, and the
HiCache transfer events come from a stand-in device the test can hold in flight.

    python -m pytest test/registered/unit/mem_cache/test_unified_hicache_transfer_lifecycle.py -v
"""

import atexit
import contextlib
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache import l2_transfer
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.memory import host_backing
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host import common as host_memory
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.tree_core_registry import _TREE_CORE_REGISTRY
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import (
    only_window,
    storage_tree_slots,
    window_evictable,
)
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    build_tri_pool,
    chain_snapshot,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Device of the test pools; stream waits are recorded on its device module.
_DEVICE = "cpu"

PAGE = 4
FULL = ComponentType.FULL


def _python_inspector(params, components):
    from sglang.test.kits.unified_radix_cache.unified_tree_core_inspector import (
        UnifiedTreeCoreInspector,
    )

    return UnifiedTreeCoreInspector(params, components)


def _rust_inspector(params, _components):
    from sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector import (
        RustUnifiedTreeCoreInspector,
    )

    return RustUnifiedTreeCoreInspector(params)


def _unified_swa_bundle(*, tokens: int = 64, swa_layers: int = 1):
    return build_test_unified_pools(
        device=_DEVICE,
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=PAGE,
        start_layer=0,
        end_layer=1 + swa_layers,
        swa_attention_layer_ids=list(range(1, 1 + swa_layers)),
        full_attention_layer_ids=[0],
        full_max_total_num_tokens=tokens,
        swa_max_total_num_tokens=tokens,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
    )


def _unified_swa():
    bundle = _unified_swa_bundle()
    return bundle.token_to_kv_pool_allocator, _Rows(bundle)


def _first_of_two_stages(allocator, second) -> None:
    """Answer capacity questions as the first of two pipeline stages, the second
    holding ``second``'s geometry."""
    allocator.install_stage_capacity(
        0, [allocator.stage_geometry(), second.stage_geometry()]
    )


class _Rows:
    """One marker per token row, read and written through the allocator's own
    virtual-to-physical translation, so a relocated row is found where it went."""

    def __init__(self, bundle):
        self.allocator = bundle.token_to_kv_pool_allocator
        self.full = bundle.token_to_kv_pool.layer_router.view("full").get_key_buffer(0)
        self.swa = bundle.token_to_kv_pool.layer_router.view("swa").get_key_buffer(0)

    def full_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self.allocator.full_attn_allocator.ids.translate(ids.to(torch.int64))

    def swa_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self.allocator.id_spaces()[self.allocator.roles.window].ids(ids)

    def markers(self, base: int, count: int) -> torch.Tensor:
        # One value per token row; float16 holds these integers exactly.
        values = torch.arange(base, base + count, dtype=torch.float16)
        return values[:, None, None].expand(count, *self.swa.shape[1:]).clone()

    def seed(self, ids: torch.Tensor, base: int):
        self.full[self.full_rows(ids)] = self.markers(base, len(ids))
        self.swa[self.swa_rows(ids)] = self.markers(base + 1000, len(ids))
        return self.read(ids)

    def read(self, ids: torch.Tensor):
        return (
            self.full[self.full_rows(ids)].clone(),
            self.swa[self.swa_rows(ids)].clone(),
        )


class _Stream:
    """Stands in for the pool device's `current_stream()`; records what it waits on."""

    def __init__(self, log: list):
        self.log = log

    def wait_event(self, event) -> None:
        self.log.append(("wait", event))

    def wait_stream(self, stream) -> None:
        self.log.append(("wait_stream", stream))

    def synchronize(self) -> None:
        pass


class _Event:
    """A device event that completes when recorded, unless its device holds it."""

    def __init__(self, device: "_Device"):
        self._device = device
        # A never-recorded CUDA event also queries as complete.
        self.done = True

    def record(self, stream=None) -> None:
        self.done = not self._device.holding
        if not self.done:
            self._device.pending.append(self)

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        # A host wait returns only once the work is done.
        self.done = True

    def wait(self, stream=None) -> None:
        pass

    def elapsed_time(self, end_event) -> float:
        return 0.0


class _Device:
    """Stands in for the device module HiCache transfers run on, so the CPU
    pools see the same events and streams whether or not an accelerator is
    visible; `hold()` keeps the copies recorded under it in flight."""

    def __init__(self):
        self.holding = False
        self.pending: list[_Event] = []
        self._current = _Stream([])

    def Event(self, **kwargs) -> _Event:
        return _Event(self)

    def Stream(self, *args, **kwargs) -> _Stream:
        return _Stream([])

    def current_stream(self, *args, **kwargs) -> _Stream:
        return self._current

    @contextlib.contextmanager
    def stream(self, stream: _Stream):
        previous, self._current = self._current, stream
        try:
            yield
        finally:
            self._current = previous

    @contextlib.contextmanager
    def hold(self):
        self.holding = True
        try:
            yield
        finally:
            self.holding = False

    def complete_pending(self) -> None:
        for event in self.pending:
            event.done = True
        self.pending.clear()


class _Copy:
    """A copy's done event, still pending."""

    def query(self) -> bool:
        return False


@contextlib.contextmanager
def _recorded_stream():
    log = []
    # Bands wait on their device module's stream.
    with mock.patch.object(
        torch.get_device_module(_DEVICE),
        "current_stream",
        lambda *args, **kwargs: _Stream(log),
    ):
        yield log


def _record_moves(allocator, log: list) -> None:
    """Log every compaction copy on either side into `log`, then perform it."""
    arena = allocator.arena
    move = arena.move_units
    sides = {allocator.full_attn_allocator.sub_pool_name}
    sides.add(allocator.swa_attn_allocator.sub_pool_name)

    def recorded(name, dst, src):
        if name in sides:
            log.append(("move", name))
        return move(name, dst, src)

    arena.move_units = recorded


class _ConfigCase(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(model_path="dummy")
        # Mamba cache setup must not resolve the dummy model through Hugging Face.
        args._mamba_cache_chunk_size = 64
        publish(args, role="tokenizer")


class TestPhysicalReservation(_ConfigCase):
    """A pending reservation blocks moves on the SWA end until its load is queued."""

    def test_pending_reservation_blocks_moves_until_its_load_is_queued(self):
        allocator, rows = _unified_swa()
        swa = allocator.swa_attn_allocator
        head = allocator.alloc(2 * PAGE)
        gap = allocator.alloc(2 * PAGE)
        tail = allocator.alloc(2 * PAGE)
        expected_head = rows.seed(head, 100)
        expected_tail = rows.seed(tail, 200)
        # The node being loaded: its FULL rows are resident, SWA is tombstoned.
        target = allocator.alloc(2 * PAGE)
        allocator.free_swa(target)

        # The reservation takes the only free SWA rows, at the band's end.
        reserved = swa.alloc_physical(2 * PAGE)
        # Stand in for the H2D copy into the reserved rows.
        rows.swa[reserved] = rows.markers(300, 2 * PAGE)
        allocator.set_full_to_swa_mapping(target, reserved)
        # An interior hole left after the reservation: once the load is queued,
        # compaction relocates the reserved rows into it.
        allocator.free(gap)

        moves = []
        _record_moves(allocator, moves)
        with _recorded_stream() as waits:
            # Not queued yet: nothing on the SWA end may move.
            self.assertEqual(swa._flush(urgent=True), 0)
            self.assertEqual(swa.flush_opportunistic(), 0)
            self.assertEqual(moves, [])

            load_done = _Copy()
            allocator.end_load_reservations()
            # Submitted: the load names the rows it writes by the owner's ids.
            swa.record_transfer(load_done, target, writes=True)
            # Queued: compaction waits on the copy, then relocates rows.
            self.assertGreater(swa._flush(urgent=True), 0)
        self.assertEqual(waits[0], ("wait", load_done))
        self.assertIn(("move", swa.sub_pool_name), moves)
        _, target_swa = rows.read(target)
        self.assertTrue(torch.equal(target_swa, rows.markers(300, 2 * PAGE)))
        self.assertTrue(torch.equal(rows.read(head)[1], expected_head[1]))
        self.assertTrue(torch.equal(rows.read(tail)[1], expected_tail[1]))
        self.assertEqual(allocator.verify_byte_accounting(), [])


class TestFloatSwaReservation(_ConfigCase):
    """The tri-pool's SWA middle floats: it relocates its pages to make room for
    a neighbour, so a load's SWA reservation must pin it as on an end pool."""

    def _float_load(self, stages: int = 1):
        """A tri-pool whose next state slot needs the float to move, and a
        load of one FULL page, one SWA page and one state slot: the
        controller, its transfers, and the counts allocated before it. With
        two ``stages``, the second holds three times the window layers."""
        bundle, allocator = build_tri_pool(page_size=PAGE)
        if stages == 2:
            _first_of_two_stages(
                allocator, build_tri_pool(page_size=PAGE, ratio=(1, 3))[1]
            )
        full, swa = allocator.full_attn_allocator, allocator.swa_attn_allocator
        states = allocator.state_slots
        mamba = allocator.mamba_allocator
        resident = allocator.alloc(4 * PAGE)
        # The Mamba end is full: its next slot needs the float to move.
        mamba.alloc(mamba.available_size())
        # A window slides past its oldest page: a hole at the float's low edge.
        allocator.free_swa(resident[:PAGE])
        moves = []
        _record_moves(allocator, moves)

        # Only what `HybridCacheController.load` reads, with production callbacks.
        controller = object.__new__(HybridCacheController)
        controller.mem_pool_device_allocator = allocator
        controller.kv_storage = kv_storage_of(None, allocator)
        controller.device = "cpu"
        controller.load_queue, controller.ack_load_queue = [], []
        swa_alloc, swa_free = controller.kv_storage.host_load_alloc(swa.sub_pool_name)
        controller.mem_pool_host = SimpleNamespace(
            entry_map={
                PoolName.SWA: SimpleNamespace(
                    device_evict_fn=None,
                    device_alloc_fn=swa_alloc,
                    device_free_fn=swa_free,
                ),
                PoolName.MAMBA: SimpleNamespace(
                    device_alloc_fn=states.alloc,
                    device_free_fn=states.free,
                    device_evict_fn=None,
                ),
            }
        )
        allocated = (full.allocated_count(), swa.allocated_count())
        # The production order: FULL, then SWA, then the Mamba checkpoint.
        transfers = [
            PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(PAGE)),
            PoolTransfer(name=PoolName.MAMBA, host_indices=torch.tensor([1])),
        ]
        return allocator, controller, transfers, allocated, moves

    def test_state_allocation_cannot_move_a_reservation_before_its_load_is_queued(
        self,
    ):
        allocator, controller, transfers, allocated, moves = self._float_load()
        full, swa = allocator.full_attn_allocator, allocator.swa_attn_allocator
        states = allocator.state_slots

        # The state slot needs the float to move, which the SWA reservation
        # taken just before forbids: the load rolls back instead.
        self.assertIsNone(
            controller.load(host_indices=torch.arange(PAGE), extra_pools=transfers)
        )
        self.assertEqual(moves, [])
        self.assertEqual(controller.load_queue, [])
        self.assertIsNone(transfers[0].device_indices)
        self.assertEqual((full.allocated_count(), swa.allocated_count()), allocated)
        self.assertEqual(allocator.verify_byte_accounting(), [])

        # Cancellation releases the pin. Trimming the leading hole can make
        # room without copying live pages; either form of reclaim is valid.
        previous_low = swa._byte_low_frontier()
        self.assertIsNotNone(states.alloc(1))
        self.assertGreater(swa._byte_low_frontier(), previous_low)
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_a_load_back_inside_its_scope_takes_every_part(self):
        """A FULL + SWA + state load that fits as a whole takes every part inside
        its scope, on one stage and as the first of two pipeline stages."""
        for stages in (1, 2):
            with self.subTest(stages=stages):
                self._load_back_inside_its_scope(stages)

    def _load_back_inside_its_scope(self, stages: int):
        allocator, controller, transfers, allocated, _ = self._float_load(stages)
        full, swa = allocator.full_attn_allocator, allocator.swa_attn_allocator
        demand = KVDemand(PAGE, {swa.sub_pool_name: PAGE}, state_slots=1)
        self.assertTrue(allocator.admits(demand))
        with allocator.scoped_physical_takes(demand):
            for band in allocator.members:
                self.assertIsNotNone(band._physical_take_scope)
            loaded = controller.load(
                host_indices=torch.arange(PAGE), extra_pools=transfers
            )
        self.assertIsNotNone(loaded)
        self.assertTrue(all(t.device_indices is not None for t in transfers))
        self.assertEqual(
            (full.allocated_count(), swa.allocated_count()),
            (allocated[0] + PAGE, allocated[1] + PAGE),
        )
        self.assertEqual(transfers[1].device_indices.numel(), 1, "the state slot")
        # As the tree does once the load is queued: bind the window's rows.
        allocator.set_full_to_swa_mapping(loaded, transfers[0].device_indices)
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_a_full_and_swa_load_back_is_scoped(self):
        """A chain of FULL and one window takes its load-back in a scope too."""
        allocator, _ = _unified_swa()
        swa = allocator.swa_attn_allocator
        demand = KVDemand(PAGE, {swa.sub_pool_name: PAGE})
        with allocator.scoped_physical_takes(demand):
            for band in allocator.members:
                self.assertIsNotNone(band._physical_take_scope)
            self.assertIsNotNone(allocator.alloc(PAGE))
        for band in allocator.members:
            self.assertIsNone(band._physical_take_scope)
        self.assertEqual(allocator.verify_byte_accounting(), [])


class TestCallerOwnedLoadDestination(_ConfigCase):
    """A load into rows the caller already owns allocates nothing, keeps those
    rows when it rolls back, and binds KV-derived side pools to the caller's
    anchor rows rather than to the destination."""

    def test_load_into_caller_owned_rows_allocates_nothing_and_keeps_them(self):
        allocator, _ = _unified_swa()
        full = allocator.full_attn_allocator
        owned = allocator.alloc(PAGE)
        anchor = allocator.alloc(PAGE)
        allocated = full.allocated_count()
        host_indices = torch.arange(PAGE)

        controller = object.__new__(HybridCacheController)
        controller.mem_pool_device_allocator = allocator
        controller.kv_storage = kv_storage_of(None, allocator)
        controller.device = "cpu"
        controller.load_queue, controller.ack_load_queue = [], []
        controller.mem_pool_host = SimpleNamespace(
            entry_map={
                PoolName.SWA: SimpleNamespace(
                    device_alloc_fn=lambda size: None,
                    device_free_fn=lambda indices: None,
                    device_evict_fn=None,
                )
            }
        )

        # A side pool that cannot allocate cancels the load; the destination
        # rows were never the load's to free.
        self.assertIsNone(
            controller.load(
                host_indices=host_indices,
                extra_pools=[
                    PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(PAGE))
                ],
                device_indices=owned,
                anchor_indices=anchor,
            )
        )
        self.assertEqual(controller.load_queue, [])
        self.assertEqual(full.allocated_count(), allocated)

        derived = PoolTransfer(name=PoolName.SWA, indices_from_pool=PoolName.KV)
        self.assertIs(
            controller.load(
                host_indices=host_indices,
                extra_pools=[derived],
                device_indices=owned,
                anchor_indices=anchor,
            ),
            owned,
        )
        self.assertEqual(full.allocated_count(), allocated)
        self.assertIs(controller.load_queue[-1].device_indices, owned)
        self.assertIs(derived.device_indices, anchor)


class TestAllocationAndTransferOrder(_ConfigCase):
    """Allocation reuses free pages without waiting on HiCache copies."""

    def test_hole_reuse_does_not_wait_for_unrelated_copies(self):
        allocator, rows = _unified_swa()
        swa = allocator.swa_attn_allocator
        source = allocator.alloc(2 * PAGE)  # a write-through D2H source (locked)
        gap = allocator.alloc(3 * PAGE)
        target = allocator.alloc(2 * PAGE)  # an H2D target owned by its load
        expected_source = rows.seed(source, 100)
        expected_target = rows.seed(target, 200)
        allocator.free(gap)
        allocator.end_load_reservations()

        with _recorded_stream() as waits:
            fresh = allocator.alloc(2 * PAGE)
            staged = swa.alloc_physical(PAGE)

        self.assertEqual(waits, [])
        # Writing the new rows leaves the copies' rows intact.
        rows.seed(fresh, 600)
        rows.swa[staged] = rows.markers(700, PAGE)
        for ids, expected in ((source, expected_source), (target, expected_target)):
            got = rows.read(ids)
            self.assertTrue(torch.equal(got[0], expected[0]))
            self.assertTrue(torch.equal(got[1], expected[1]))


class _UnifiedHiCacheCase(_ConfigCase):
    """A FULL+SWA `UnifiedRadixCache` with HiCache over the unified pool and no
    storage backend, so the host side is the shared page-envelope pool. The
    TreeCore is whichever backend loads (Rust, else Python)."""

    window = 2 * PAGE

    def _cache(
        self,
        *,
        write_policy: str = "write_through",
        tokens: int = 128,
    ):
        server_args = ServerArgs(
            model_path="dummy",
            page_size=PAGE,
            enable_unified_memory=True,
            hicache_write_policy=write_policy,
            hicache_mem_layout="layer_first",
            hicache_host_memory_mode="cache",
        )
        set_global_server_args_for_scheduler(server_args)
        bundle = _unified_swa_bundle(tokens=tokens)
        self.allocator = bundle.token_to_kv_pool_allocator
        self.rows = _Rows(bundle)
        self.req_to_token_pool = ReqToTokenPool(
            size=4, row_width=tokens, device=_DEVICE, enable_memory_saver=False
        )
        params = CacheInitParams(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            page_size=PAGE,
            disable=False,
            sliding_window_size=self.window,
            tree_slots=storage_tree_slots(self.allocator.storage, window=self.window),
        )
        with mock.patch.dict(
            _TREE_CORE_REGISTRY, {"python": _python_inspector, "rust": _rust_inspector}
        ):
            cache = UnifiedRadixCache(params=params)
        self.device = _Device()
        # Patched until after the host pools are released: CPU host tensors
        # need no page-locking, and every transfer event comes from `self.device`.
        for patcher in (
            mock.patch.object(host_memory, "_cuda_host_register"),
            mock.patch.object(host_backing, "_cuda_host_unregister"),
            mock.patch.object(cache_controller, "device_module", self.device),
            mock.patch.object(l2_transfer, "device_module", self.device),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        cache.init_hicache(server_args, params)
        atexit.unregister(cache.shutdown)
        self.addCleanup(cache.release_host_resources)
        controller = cache.cache_controller
        self.cache = cache
        self.controller = controller
        # The window sub-pool names its host pool; the tree numbers its slot.
        self.window_pool = only_window(cache)
        self.window_slot = cache.slot_id(TREE_WINDOW)
        # Compaction and frees wait through this stand-in stream.
        stream = _recorded_stream()
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)
        return cache

    def _insert(self, tokens, base):
        ids = self.allocator.alloc(len(tokens))
        expected = self.rows.seed(ids, base)
        self.cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=ids))
        return ids, expected

    def _match(self, tokens):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )

    def _assert_rows(self, ids, expected, *, swa_tail: int):
        full, swa = self.rows.read(ids)
        self.assertTrue(torch.equal(full, expected[0]))
        self.assertTrue(torch.equal(swa[-swa_tail:], expected[1][-swa_tail:]))


class TestWriteThroughAck(_UnifiedHiCacheCase):
    """A write-through backup pins its device rows until its copy's event completes."""

    def test_rows_stay_pinned_while_the_backup_is_in_flight(self):
        self._cache(write_policy="write_through", tokens=64)
        tokens = list(range(1, 9))
        with self.device.hold():
            self._insert(tokens, 100)
            self.cache.flush_pending_backups()
        node = self._match(tokens).last_device_node
        core = self.cache.tree_core

        self.cache.writing_check()
        self.assertEqual(len(self.controller.ack_write_queue), 1)
        self.assertEqual(core.get_component_device_lock_ref(node, FULL), 1)

        self.device.complete_pending()
        self.cache.writing_check()
        self.assertEqual(self.controller.ack_write_queue, [])
        self.assertEqual(core.get_component_device_lock_ref(node, FULL), 0)
        self.cache.sanity_check()


class TestSwaLoadBackReservation(_UnifiedHiCacheCase):
    """Cache-mode SWA load-back loads into physical reservations."""

    def test_reservation_retries_once_after_device_eviction(self):
        self._cache(write_policy="write_through", tokens=64)
        swa = self.allocator.swa_attn_allocator
        # Tree-owned rows fill the SWA end; once their backups are acked,
        # device eviction may reclaim them.
        fillers = 0
        while self.allocator.swa_available_size() >= 2 * PAGE:
            fillers += 1
            self._insert(
                list(range(100 * fillers, 100 * fillers + PAGE)), 100 * fillers
            )
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        # Admission stops at its target before this band exhausts its physical
        # span. Hold that spare span so this test exercises eviction on retry.
        spare = swa.alloc_physical(swa.available_size())
        self.assertIsNotNone(spare)
        entry = self.controller.mem_pool_host.entry_map[self.window_pool]
        evict = entry.device_evict_fn
        evictions = []

        def recorded_evict(need_size):
            evictions.append(need_size)
            return evict(need_size)

        transfer = PoolTransfer(
            name=self.window_pool, host_indices=torch.arange(2 * PAGE)
        )
        with mock.patch.object(entry, "device_evict_fn", side_effect=recorded_evict):
            result = self.controller._resolve_device_transfers(
                [transfer], kv_device_indices=torch.empty(0, dtype=torch.int64)
            )

        # No room on the first try; one device eviction makes it.
        self.assertIsNotNone(result)
        self.assertEqual(evictions, [2 * PAGE])
        swa.cancel_physical_reservation(transfer.device_indices)
        swa.cancel_physical_reservation(spare)
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()


class _LoadBackCase(_UnifiedHiCacheCase):
    """Admits a request that matches host-only KV, as the scheduler does."""

    def _adder(self, num_mixed_decode_tokens: int = 0):
        running = mock.MagicMock()
        running.reqs = []
        return PrefillAdder(
            page_size=PAGE,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=running,
            new_token_ratio=1.0,
            rem_input_tokens=10_000,
            rem_chunk_tokens=None,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            priority_scheduling_preemption_threshold=0,
        )

    def _request(self, tokens, rid: str = "load-back"):
        match = self._match(tokens)
        req = mock.MagicMock(spec=Req)
        req.rid = rid
        req.session = None
        req.bidir_prefix_len = -1
        req.extra_key = None
        req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        req.priority = 0
        req.prefix_len = match.device_prefix_len
        req.last_node = match.last_device_node
        req.best_match_node = match.best_match_node
        req.full_untruncated_fill_ids = list(tokens)
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=PAGE, ignore_eos=False)
        req.host_hit_length = match.host_hit_length
        req.matched_window_host_hit_lengths = dict(match.window_host_hit_lengths)
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.window_host_hit_lengths = dict(match.window_host_hit_lengths)
        req.retracted_stain = False
        req.beam_group = None
        req.needs_host_load_back.return_value = True
        req.finished.return_value = False
        req.materialized_host_hit_len.return_value = match.host_hit_length
        req.fulfilled_storage_hit_len.return_value = 0
        req.kv = ReqKvInfo(
            cache_protected_len=match.device_prefix_len, mamba_pool_idx=None
        )
        type(req).extend_len = mock.PropertyMock(
            side_effect=lambda: req.extend_end - req.prefix_len
        )
        return req

    def _locks(self, node):
        core = self.cache.tree_core
        return (
            core.get_component_device_lock_ref(node, FULL),
            core.get_component_host_lock_ref(node, FULL),
            core.get_component_host_lock_ref(node, self.window_slot),
        )


class TestLoadBackAdmission(_LoadBackCase):
    """PrefillAdder load-back admission over the real cache and shared budget."""

    def _host_pressure(self):
        """A host-only match, a host pool with almost no room, and an unbacked
        device victim whose write-back needs host room."""
        self._cache(write_policy="write_back", tokens=64)
        match_tokens = list(range(1, 17))
        _, expected = self._insert(match_tokens, 100)
        self.cache.evict(EvictParams(num_tokens=len(match_tokens)))
        host = self.cache.host_pool_group
        filler = 1000
        while host.available_size() >= 2 * len(match_tokens):
            tokens = list(range(filler, filler + 16))
            self._insert(tokens, 300)
            self.cache.evict(EvictParams(num_tokens=len(tokens)))
            filler += 100
        # Reclaim prices the shared pool jointly: the window rows free a full
        # request part of the way, so the victim must leave too little room for
        # the load and its new tokens together, not just for the full rows.
        self._insert(list(range(5000, 5048)), 500)
        return match_tokens + list(range(17, 25)), expected

    def test_host_match_stays_pinned_while_reclaim_evicts_host_leaves(self):
        tokens, expected = self._host_pressure()
        req = self._request(tokens)
        node = req.best_match_node
        evict_host = self.cache.evict_host
        pins_during_host_eviction = []

        def recorded(*args, **kwargs):
            pins_during_host_eviction.append(self._locks(node)[1:])
            return evict_host(*args, **kwargs)

        with mock.patch.object(self.cache, "evict_host", side_effect=recorded):
            verdict = self._adder().add_one_req(
                req, has_chunked_req=False, truncation_align_size=None
            )

        self.assertIs(verdict, AddReqResult.CONTINUE)
        # Reclaim had to make host room, and the match was pinned meanwhile.
        self.assertTrue(pins_during_host_eviction)
        for full_pin, swa_pin in pins_during_host_eviction:
            self.assertGreater(full_pin, 0)
            self.assertGreater(swa_pin, 0)
        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        # The CPU copy survived until the load, so the request sees its data.
        full, swa = self.rows.read(self.cache.prefix_device_indices(req))
        self.assertTrue(torch.equal(full, expected[0]))
        self.assertTrue(torch.equal(swa[-self.window :], expected[1][-self.window :]))
        # Only the request's own device lock is left once the load is acked.
        self.assertEqual(self._locks(node), (1, 0, 0))
        self.cache.sanity_check()

    def test_shared_budget_reclaims_for_the_load_and_pending_demand(self):
        # FULL stays resident under a host-only SWA window.
        self._cache(write_policy="write_through", tokens=80)
        tokens = list(range(1, 17))
        _, expected = self._insert(tokens, 100)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(window_num_tokens={self.window_pool: len(tokens)}))
        req = self._request(tokens + list(range(17, 21)))
        # A running request locks its whole path; only its SWA past the window
        # can be reclaimed.
        running = list(range(5000, 5040))
        running_ids, running_expected = self._insert(running, 500)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        running_node = self._match(running).last_device_node
        pin = self.cache.inc_lock_ref(running_node).to_dec_params()
        reclaimable_swa = window_evictable(self.cache)
        # The batch's decode tokens are pending demand on both bands. With
        # them, the load fits the shared gap only after that SWA is reclaimed.
        decode = 6 * PAGE
        moves = []
        _record_moves(self.allocator, moves)

        verdict = self._adder(num_mixed_decode_tokens=decode).add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )

        self.assertIs(verdict, AddReqResult.CONTINUE)
        self.assertEqual(len(self.controller.load_queue), 1)
        # The queued load blocks every page move. The batch's own extend and
        # the pending decode tokens still fit.
        moved = len(moves)
        own = self.allocator.alloc(PAGE)
        pending = self.allocator.alloc(decode)
        self.assertIsNotNone(own)
        self.assertIsNotNone(pending)
        self.assertEqual(len(moves), moved)
        # That room came from reclaiming the running request's out-of-window
        # SWA; its FULL rows and its window stay.
        self.assertLess(window_evictable(self.cache), reclaimable_swa)
        self._assert_rows(running_ids, running_expected, swa_tail=self.window)

        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        full, swa = self.rows.read(self.cache.prefix_device_indices(req))
        self.assertTrue(torch.equal(full, expected[0]))
        self.assertTrue(torch.equal(swa[-self.window :], expected[1][-self.window :]))
        self.allocator.free(torch.cat([own, pending]))
        self.cache.dec_lock_ref(running_node, pin)
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()

    def test_a_drain_ends_a_queued_backup_and_an_unacknowledged_load_back(self):
        """A paused scheduler polls no copy, so the drain must finish them itself."""
        self._cache(write_policy="write_through", tokens=64)
        tokens = list(range(1, 17))
        self._insert(tokens, 100)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(num_tokens=len(tokens)))
        verdict = self._adder().add_one_req(
            self._request(tokens + list(range(17, 25))),
            has_chunked_req=False,
            truncation_align_size=None,
        )
        self.assertIs(verdict, AddReqResult.CONTINUE)
        self.cache.ready_to_load_host_cache()
        self._insert(list(range(100, 108)), 200)
        self.assertTrue(self.cache.ongoing_load_back)
        self.assertTrue(self.cache.ongoing_write_through)

        self.cache.drain_host_transfers()

        self.assertFalse(self.cache.transfers_in_flight())
        self.assertFalse(self.controller.ack_write_queue)
        self.assertFalse(self.controller.ack_load_queue)
        self.cache.sanity_check()

    # Window copies name their rows by the owner's token ids and translate them
    # when submitted, so page moves need no pin while copies are queued or
    # unacknowledged.

    def test_pricing_ignores_queued_and_unacknowledged_copies(self):
        self._cache(write_policy="write_through", tokens=64)
        self._insert(list(range(1, 17)), 100)
        self.assertTrue(self.cache.queued_backups)
        queued = chain_snapshot(self.allocator)
        self.cache.flush_pending_backups()
        self.assertTrue(self.controller.ack_write_queue)
        unacknowledged = chain_snapshot(self.allocator)
        self.cache.writing_check()
        self.assertEqual(queued, chain_snapshot(self.allocator))
        self.assertEqual(unacknowledged, chain_snapshot(self.allocator))

    def test_queued_backup_follows_a_window_move_and_loads_back(self):
        self._cache(write_policy="write_through", tokens=64)
        swa = self.allocator.swa_attn_allocator
        # Window rows below the node, freed once its backup is queued: the
        # node's window pages then move down into them.
        gap = self.allocator.alloc(2 * PAGE)
        tokens = list(range(1, 17))
        ids, expected = self._insert(tokens, 100)
        self.assertTrue(self.cache.queued_backups)
        before = self.rows.swa_rows(ids)
        self.allocator.free(gap)
        moves = []
        _record_moves(self.allocator, moves)
        with _recorded_stream():
            self.assertGreater(swa._flush(urgent=True), 0)
        self.assertIn(("move", swa.sub_pool_name), moves)
        after = self.rows.swa_rows(ids)
        vacated = before[~torch.isin(before, after)]
        self.assertGreater(vacated.numel(), 0)
        # Reuse of the vacated rows: a copy still aimed at them reads this.
        self.rows.swa[vacated] = -7
        self._assert_rows(ids, expected, swa_tail=self.window)

        # Submitted after the move: the copy reads where the rows went.
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(window_num_tokens={self.window_pool: len(tokens)}))
        req = self._request(tokens + list(range(17, 21)))
        verdict = self._adder().add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIs(verdict, AddReqResult.CONTINUE)
        (op,) = self.controller.load_queue
        (window,) = [t for t in op.pool_transfers if t.name == self.window_pool]
        owner = self.cache.prefix_device_indices(req)[-len(window.device_indices) :]
        # The load-back's bound rows go by the owner's ids until submission.
        self.assertTrue(torch.equal(window.device_indices, owner.to(torch.int64)))
        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        full, swa_rows = self.rows.read(self.cache.prefix_device_indices(req))
        self.assertTrue(torch.equal(full, expected[0]))
        self.assertTrue(
            torch.equal(swa_rows[-self.window :], expected[1][-self.window :])
        )
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()

    def test_reserved_rows_moved_before_submission_receive_the_load(self):
        # A queued load-back's window rows stop being fixed once the tree names
        # them by owner ids; a move before submission is followed by the copy.
        self._cache(write_policy="write_through", tokens=64)
        swa = self.allocator.swa_attn_allocator
        tokens = list(range(1, 17))
        ids, expected = self._insert(tokens, 100)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(window_num_tokens={self.window_pool: len(tokens)}))
        # Window rows that end up below the load's reservation, freed once the
        # load is queued so that compaction moves the reserved rows into them.
        gap = self.allocator.alloc(2 * PAGE)
        req = self._request(tokens + list(range(17, 21)))
        verdict = self._adder().add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIs(verdict, AddReqResult.CONTINUE)
        (op,) = self.controller.load_queue
        (window,) = [t for t in op.pool_transfers if t.name == self.window_pool]
        prefix = self.cache.prefix_device_indices(req)
        owner = prefix[-len(window.device_indices) :].to(torch.int64)
        self.assertTrue(torch.equal(window.device_indices, owner))
        # Queued and named by owner ids: nothing of it is fixed any more.
        self.assertEqual(dict(swa.usage.fixed), {})
        before = self.rows.swa_rows(owner)
        self.allocator.free(gap)
        moves = []
        _record_moves(self.allocator, moves)
        with _recorded_stream():
            self.assertGreater(swa._flush(urgent=True), 0)
        self.assertIn(("move", swa.sub_pool_name), moves)
        after = self.rows.swa_rows(owner)
        self.assertFalse(torch.equal(before, after))
        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        full, swa_rows = self.rows.read(self.cache.prefix_device_indices(req))
        self.assertTrue(torch.equal(full, expected[0]))
        self.assertTrue(
            torch.equal(swa_rows[-self.window :], expected[1][-self.window :])
        )
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()

    def test_a_later_load_back_moves_a_queued_one_under_pipeline_stages(self):
        """A later load-back in the same pass is realized by compacting the window
        band through a queued load-back's rows, which hold no page fixed, on one
        stage and as the first of two pipeline stages."""
        for stages in (1, 2):
            with self.subTest(stages=stages):
                self._later_load_back_moves_a_queued_one(stages)

    def _later_load_back_moves_a_queued_one(self, stages: int):
        tokens = 96
        self._cache(write_policy="write_through", tokens=tokens)
        swa = self.allocator.swa_attn_allocator
        first, second = list(range(1, 17)), list(range(201, 217))
        _, first_expected = self._insert(first, 100)
        _, second_expected = self._insert(second, 300)
        self.cache.flush_pending_backups()
        self.cache.writing_check()
        self.cache.evict(EvictParams(window_num_tokens={self.window_pool: 32}))
        if stages == 2:
            _first_of_two_stages(
                self.allocator,
                _unified_swa_bundle(
                    tokens=tokens, swa_layers=3
                ).token_to_kv_pool_allocator,
            )
        # Window rows above the first load's reservation, freed once it is queued.
        gap = self.allocator.alloc(16 * PAGE)
        adder = self._adder()
        first_req = self._request(first + list(range(17, 21)), rid="first")
        verdict = adder.add_one_req(
            first_req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIs(verdict, AddReqResult.CONTINUE)
        (op,) = self.controller.load_queue
        (window,) = [t for t in op.pool_transfers if t.name == self.window_pool]
        self.assertEqual(dict(swa.usage.fixed), {})
        self.allocator.free_swa(gap)
        # Owner pages fill the shared middle: the second load's layout must
        # compact the window band through the queued load's rows.
        for _ in range(4):
            self.assertIsNotNone(self.allocator.full_attn_allocator.alloc(PAGE))
        before = self.rows.swa_rows(window.device_indices)

        second_req = self._request(second + list(range(217, 221)), rid="second")
        verdict = adder.add_one_req(
            second_req, has_chunked_req=False, truncation_align_size=None
        )

        self.assertIs(verdict, AddReqResult.CONTINUE)
        self.assertEqual(len(self.controller.load_queue), 2)
        self.assertFalse(torch.equal(before, self.rows.swa_rows(window.device_indices)))
        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        for req, expected in (
            (first_req, first_expected),
            (second_req, second_expected),
        ):
            self._assert_rows(
                self.cache.prefix_device_indices(req), expected, swa_tail=self.window
            )
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()


class TestCapturedRowsFollowTheKv(_LoadBackCase):
    """Routed-experts rows are indexed by device KV slot; HiCache moves the KV between
    device and host slots, so the rows must move with it (R3 routing replay)."""

    LAYERS, TOPK = 2, 3

    def setUp(self):
        super().setUp()
        # Indexed by token id, which tops out below the allocator's whole range.
        buffer = torch.zeros((4096, self.LAYERS, self.TOPK), dtype=torch.int32)
        self.capturer = SimpleNamespace(
            host_cache=SimpleNamespace(
                buffer=buffer,
                num_layers=self.LAYERS,
                topk_size=self.TOPK,
                name="routed_experts",
            )
        )
        for target, value in (
            (
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                self.capturer,
            ),
            (
                "sglang.srt.state_capturer.indexer_topk.get_global_indexer_capturer",
                None,
            ),
        ):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _routing(self, ids, seed):
        g = torch.Generator().manual_seed(seed)
        rows = torch.randint(
            1,
            1 << 20,
            (len(ids), self.LAYERS, self.TOPK),
            generator=g,
            dtype=torch.int32,
        )
        self.capturer.host_cache.buffer[ids.to(torch.int64)] = rows
        return rows

    def _host_only(self, write_policy):
        """A node with routing, backed up and evicted from the device; its device
        slots then serve another request, which overwrites their routing."""
        self._cache(write_policy=write_policy, tokens=64)
        tokens = list(range(1, 17))
        # The forward writes the routing before the node is inserted (and, under
        # write-through, backed up).
        ids = self.allocator.alloc(len(tokens))
        self.rows.seed(ids, 100)
        routing = self._routing(ids, seed=1)
        self.cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=ids))
        if write_policy == "write_through":
            self.cache.flush_pending_backups()
            self.cache.writing_check()
        self.cache.evict(EvictParams(num_tokens=len(tokens)))
        self.capturer.host_cache.buffer[ids.to(torch.int64)] = -1
        return tokens, routing

    def _load_back(self, tokens):
        req = self._request(tokens + list(range(17, 25)))
        verdict = self._adder().add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIs(verdict, AddReqResult.CONTINUE)
        self.cache.ready_to_load_host_cache()
        self.cache.loading_check()
        return req

    def test_the_carry_store_is_allocated_with_the_host_pool(self):
        self._cache(write_policy="write_through", tokens=64)

        store = self.capturer._hicache_carry.store
        self.assertEqual(store.shape[0], self.controller.mem_pool_host.size)

    def test_a_host_hit_loads_the_routing_its_tokens_produced(self):
        for write_policy in ("write_back", "write_through"):
            with self.subTest(write_policy=write_policy):
                tokens, routing = self._host_only(write_policy)

                req = self._load_back(tokens)

                loaded = self.cache.prefix_device_indices(req)[: len(tokens)]
                self.assertTrue(
                    torch.equal(
                        self.capturer.host_cache.buffer[loaded.to(torch.int64)], routing
                    )
                )
                self.cache.sanity_check()

    def test_a_failed_on_allocated_queues_no_write_and_returns_the_host_slots(self):
        self._cache(write_policy="write_through", tokens=64)
        ids = self.allocator.alloc(2 * PAGE)
        host = self.controller.mem_pool_host
        free_before, queued_before = (
            host.available_size(),
            len(self.controller.write_queue),
        )

        def carry(host_indices):
            raise RuntimeError("carry failed")

        with self.assertRaisesRegex(RuntimeError, "carry failed"):
            self.controller.write(device_indices=ids, on_allocated=carry)

        self.assertEqual(host.available_size(), free_before)
        self.assertEqual(len(self.controller.write_queue), queued_before)
        self.allocator.free(ids)

    def test_a_failed_carry_load_frees_the_rows_and_leaves_no_lock(self):
        tokens, _ = self._host_only("write_back")
        req = self._request(tokens + list(range(17, 25)))
        node = req.best_match_node
        locks_before = self._locks(node)
        free_before = self.allocator.full_available_size()

        with mock.patch(
            "sglang.srt.state_capturer.hicache_carry.load",
            side_effect=RuntimeError("carry failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "carry failed"):
                self._adder().add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

        self.assertEqual(self._locks(node), locks_before)
        self.assertEqual(self.allocator.full_available_size(), free_before)
        self.assertFalse(self.controller.load_queue)
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()

    def _finished(self, prompt, output, ids):
        """A request whose stop token's slot was committed by the overlap overshoot."""
        tokens = prompt + output
        (row,) = self.req_to_token_pool.alloc_rows(1)
        self.req_to_token_pool.req_to_token[row, : len(ids)] = ids
        req = mock.MagicMock(spec=Req)
        req.rid = "finished"
        req.extra_key = req.cache_salt = req.session_id = req.session = None
        req.kv_rotation_base = None
        req.priority = 0
        req.skip_radix_cache_insert = False
        req.swa_branching_seqlen = None
        req.lock = None
        req.origin_input_ids = array("q", prompt)
        req.output_ids = array("q", output)
        req.output_ids_through_stop = array("q", output)
        req.full_untruncated_fill_ids = array("q", tokens)
        req.extend_end = len(tokens)
        req.get_fill_ids.return_value = array("q", tokens)
        req.finished.return_value = True
        req.finished_reason = "stop"
        req.owned_kv_len.return_value = len(ids)
        req.kv = ReqKvInfo(
            req_pool_idx=row,
            kv_committed_len=len(ids),
            kv_allocated_len=len(ids),
            cache_protected_len=0,
            mamba_pool_idx=None,
        )
        return req

    def test_a_finished_requests_stop_token_page_is_not_backed_up(self):
        """Overlap forwards the stop token once more and commits its slot before that
        forward writes its routing. A page ending in the stop token is left out of the
        finish checkpoint, so write-through never backs up its unwritten row."""
        from sglang.srt.mem_cache.common import release_kv_cache

        self._cache(write_policy="write_through", tokens=64)
        prompt, output = list(range(1, 6)), list(range(6, 9))  # 8 tokens, 2 pages
        ids = self.allocator.alloc(len(prompt) + len(output))
        self.rows.seed(ids, 100)
        self._routing(ids[:-1], seed=3)  # the stop token's row is not written yet

        # The request-row registry is the scheduler's; the tree's checkpoint is the subject.
        with mock.patch("sglang.srt.mem_cache.common.kv_storage_of"):
            release_kv_cache(
                self._finished(prompt, output, ids), self.cache, checkpoint=True
            )
        self.cache.flush_pending_backups()
        self.cache.writing_check()

        match = self._match(prompt + output)
        self.assertEqual(match.device_prefix_len, PAGE)
        self.assertEqual(self.allocator.verify_byte_accounting(), [])
        self.cache.sanity_check()

    def test_a_retracted_requests_routing_comes_back_with_its_kv(self):
        self._cache(write_policy="write_through", tokens=64)
        seqlen = 2 * PAGE + 1
        ids = self.allocator.alloc(seqlen - 1)
        self.req_to_token_pool.req_to_token[0, : len(ids)] = ids
        req = SimpleNamespace(
            rid="retracted",
            seqlen=seqlen,
            kv=ReqKvInfo(cache_protected_len=0, mamba_pool_idx=None),
        )
        req.kv.req_pool_idx = 0
        routing = self._routing(ids, seed=2)

        backup = self.cache.backup_kv_cache(req)
        self.assertIsNotNone(backup)
        self.allocator.free(ids)
        self.capturer.host_cache.buffer[ids.to(torch.int64)] = -1
        holder = self.allocator.alloc(
            len(ids)
        )  # the old slots, taken by another request
        new_ids = self.allocator.alloc(len(ids))
        self.req_to_token_pool.req_to_token[0, : len(new_ids)] = new_ids
        self.cache.restore_kv_cache(req, backup)

        self.assertTrue(
            torch.equal(
                self.capturer.host_cache.buffer[new_ids.to(torch.int64)], routing
            )
        )
        self.allocator.free(holder)


class TestWritePolicySwitch(_UnifiedHiCacheCase):
    """Attaching storage with write_through over a write_back host tree."""

    def _policy_state(self):
        cache, controller = self.cache, self.controller
        return (
            controller.write_policy,
            cache.write_through_threshold,
            cache.is_write_back,
            cache.prefetch_stop_policy,
            cache.enable_storage,
            controller.storage_backend,
            controller.storage_backend_type,
        )

    def test_incompatible_host_tree_is_rejected_without_side_effects(self):
        self._cache(write_policy="write_back", tokens=64)
        self._insert(list(range(1, 9)), 100)
        self._insert(list(range(1, 17)), 200)
        # Write-back backs up only the evicted leaf: a host suffix below an
        # unbacked FULL parent.
        self.cache.evict(EvictParams(num_tokens=8))
        before = self._policy_state()

        with mock.patch.object(
            self.controller, "attach_storage_backend"
        ) as attach_backend:
            ok, message = self.cache._storage_attachment.attach(
                "mori", hicache_write_policy="write_through"
            )

        self.assertFalse(ok)
        self.assertIn("from write_back to write_through", message)
        attach_backend.assert_not_called()
        self.assertEqual(self._policy_state(), before)
        self.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
