"""Host reloads must preserve ID domains, allocation ownership, and stream order."""

import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _split_hicache_size
from sglang.srt.mem_cache.kv.memory.host_backing import _SharedPageEnvelopeHostBacking
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    chain_snapshot,
    hold_every_band,
    release_every_band,
)

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")


class TestHiCacheIndexDomains(unittest.TestCase):
    def test_dcp_translation_uses_local_virtual_ids(self):
        # Two non-adjacent pages, relocated to different physical pages.
        page_size, dcp_size = 4, 2
        logical = torch.cat((torch.arange(8, 16), torch.arange(24, 32)))
        v2p = torch.tensor([0, 5, 4, 2])

        def translate(ids):
            return v2p[ids // page_size] * (page_size * 3) + ids % page_size

        transfer = L2Transfer(
            SimpleNamespace(dcp_size=dcp_size),
            SimpleNamespace(),
            logical.clone(),
            logical,
            device_translate=translate,
        )
        resolved = L2TransferEngine._resolve_device_indices(transfer)
        for rank in range(dcp_size):
            expected = translate(maybe_dcp_kernel_indices(logical, dcp_size, rank))
            torch.testing.assert_close(
                maybe_dcp_kernel_indices(resolved, dcp_size, rank), expected
            )

    def test_fixed_size_uses_host_capacity_for_shared_buffers(self):
        pools = [
            SimpleNamespace(host_capacity_bytes=n, get_kv_size_bytes=lambda: (0, 0))
            for n in (600, 300, 100)
        ]
        self.assertEqual(_split_hicache_size(10, tuple(pools)), (6, 3, 1))


class TestHostGateCapacity(unittest.TestCase):
    def test_capacity_read_tracks_holds(self):
        from test_unified_capacity_memo import _build

        from sglang.test.unified_allocator_fixtures import (
            largest_take,
            setup_allocator_context,
        )

        setup_allocator_context()
        inst, allocator, kvcache = _build(lazy=True)
        ids = inst._alloc(allocator, kvcache, 8)
        allocator.free_swa(ids[2:6])
        owner = allocator.full_attn_allocator.sub_pool_name
        before = largest_take(allocator, owner)
        hold_every_band(allocator)
        # A held band's holes cannot be compacted away: the take shrinks.
        self.assertGreater(before, largest_take(allocator, owner))
        self.assertTrue(any(band.blocked for band in chain_snapshot(allocator).bands))
        self.assertEqual(allocator.verify_byte_accounting(), [])
        release_every_band(allocator)
        self.assertEqual(largest_take(allocator, owner), before)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestTransferStreamOrdering(unittest.TestCase):
    def test_write_back_drain_waits_for_forward_before_copying_queued_nodes(self):
        from sglang.srt.managers.cache_controller import (
            CacheOperation,
            HiCacheController,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        values = torch.full((8,), -1, dtype=torch.int64, device="cuda")
        expected = torch.arange(8, dtype=torch.int64, device="cuda")
        copied = torch.empty(8, dtype=torch.int64, pin_memory=True)
        forward = torch.cuda.Stream()
        engine = L2TransferEngine("kernel")
        host = SimpleNamespace(
            prepare_transfer_indices=lambda h, d, backend: (h, d),
            backup_from_device_all_layer_physical=lambda pool, h, d, backend: (
                copied.copy_(values[d], non_blocking=True)
            ),
        )
        controller = HiCacheController.__new__(HiCacheController)
        controller.write_fence_stream = forward
        controller.l2_transfer_engine = engine
        controller.mem_pool_device_allocator = Mock()
        controller.kv_storage = None
        controller.ack_write_queue = []
        # A tick's queued backup and the eviction victim share one drain.
        controller.write_queue = [
            CacheOperation(torch.arange(4), torch.arange(4, device="cuda"), 1),
            CacheOperation(torch.arange(4, 8), torch.arange(4, 8, device="cuda"), 2),
        ]
        controller._move_write_operation = lambda op: (
            op.host_indices,
            op.device_indices,
            op.pool_transfers,
        )
        controller._l2_transfers = lambda h, d, extra: [
            L2Transfer(host, SimpleNamespace(), h, d)
        ]
        controller._num_tokens_by_pool = lambda op: {}
        controller._transfer_num_bytes = lambda op: 64
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.cache_controller = controller
        cache.ongoing_write_through = {1: None, 2: None}
        cache._fenced_write_acks = deque()
        cache._finish_write_through_ack = cache.ongoing_write_through.pop
        cache.metrics_collector = None
        cache.queued_backups = {}
        # Warm up temporary allocations so cudaMalloc cannot hide a missing fence.
        operations = list(controller.write_queue)
        cache.writing_check(write_back=True)
        controller.write_queue = operations
        cache.ongoing_write_through.update({1: None, 2: None})
        torch.cuda.synchronize()

        with torch.cuda.stream(forward):
            torch.cuda._sleep(100_000_000)
            values.copy_(expected)
        try:
            cache.writing_check(write_back=True)
            self.assertTrue(torch.equal(copied, torch.arange(8)))
            self.assertEqual(controller.write_queue, [])
            self.assertEqual(controller.ack_write_queue, [])
            self.assertEqual(cache.ongoing_write_through, {})
        finally:
            forward.synchronize()

    def test_load_translation_follows_supplied_start_event(self):
        # The start event precedes translation; transfer must wait for both.
        engine = L2TransferEngine("kernel")
        ids = torch.tensor([2, 4, 7], device="cuda")
        output = torch.full_like(ids, -1)
        resolved = torch.full_like(ids, -2)
        torch.cuda.synchronize()
        start = torch.cuda.Event()
        start.record()

        def translate(indices):
            # Translation runs on the index stream, never behind queued copies.
            self.assertEqual(torch.cuda.current_stream(), engine.index_stream)
            torch.cuda._sleep(20_000_000)
            resolved.copy_(indices + 100)
            return resolved

        host = SimpleNamespace(
            layer_num=1,
            prepare_transfer_indices=lambda host, device, backend: (host, device),
            load_to_device_per_layer_physical=lambda pool, h, d, layer, backend, **kw: (
                output.copy_(d)
            ),
        )
        transfer = L2Transfer(
            host, SimpleNamespace(), torch.arange(3), ids, device_translate=translate
        )
        completion = engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=1, start_event=start
        )
        completion.finish_event.synchronize()
        torch.testing.assert_close(output.cpu(), torch.tensor([102, 104, 107]))

    def test_load_back_enqueues_layers_only_ahead_of_reads(self):
        from sglang.srt.managers.cache_controller import LayerDoneCounter

        window = envs.SGLANG_HICACHE_LOAD_BACK_LAYER_WINDOW.get()
        num_layers = window + 4
        engine = L2TransferEngine("kernel")
        enqueued = []
        output = torch.zeros(num_layers, dtype=torch.int64, device="cuda")

        def load(pool, host_indices, device_indices, layer, backend, **kwargs):
            enqueued.append(layer)
            output[layer] = layer + 1

        host = SimpleNamespace(
            layer_num=num_layers,
            prepare_transfer_indices=lambda host, device, backend: (host, device),
            load_to_device_per_layer_physical=load,
        )
        transfer = L2Transfer(
            host, SimpleNamespace(), torch.arange(2), torch.arange(2, device="cuda")
        )
        counter = LayerDoneCounter(num_layers)
        event = counter.events[counter.update_producer()]
        submission = engine.begin_host_to_device(
            [transfer], transfer_layer_id_max=num_layers, on_layer_done=event.complete
        )
        event.attach_submission(submission)
        self.assertEqual(enqueued, list(range(window)))

        event.wait(1)
        self.assertEqual(enqueued, list(range(window + 2)))
        self.assertEqual(output[1].item(), 2)
        self.assertFalse(submission.finished)

        counter.finish_submissions()
        self.assertEqual(enqueued, list(range(num_layers)))
        self.assertTrue(submission.finished)
        submission.completion.finish_event.synchronize()
        torch.testing.assert_close(output.cpu(), torch.arange(1, num_layers + 1))

    def test_pp_follower_enqueues_acked_load_back_before_unlock(self):
        from sglang.srt.managers.cache_controller import HiCacheAck, LayerDoneCounter
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        num_layers = envs.SGLANG_HICACHE_LOAD_BACK_LAYER_WINDOW.get() + 4
        engine = L2TransferEngine("kernel")
        enqueued = []

        def load(pool, host_indices, device_indices, layer, backend, **kwargs):
            enqueued.append(layer)

        host = SimpleNamespace(
            layer_num=num_layers,
            prepare_transfer_indices=lambda host, device, backend: (host, device),
            load_to_device_per_layer_physical=load,
        )
        transfer = L2Transfer(
            host, SimpleNamespace(), torch.arange(2), torch.arange(2, device="cuda")
        )
        counter = LayerDoneCounter(num_layers)
        event = counter.events[counter.update_producer()]
        submission = engine.begin_host_to_device(
            [transfer], transfer_layer_id_max=num_layers, on_layer_done=event.complete
        )
        event.attach_submission(submission)
        self.assertFalse(submission.finished)

        cache = object.__new__(UnifiedRadixCache)
        cache.components = {}
        cache.pp_rank = 1
        cache.buffer_pipeline = None
        cache.metrics_collector = None
        cache.cache_controller = SimpleNamespace(
            ack_load_queue=[
                HiCacheAck(
                    submission.completion.start_event,
                    submission.completion.finish_event,
                    node_ids=[7],
                    num_tokens=2,
                )
            ],
            finish_load_submissions=counter.finish_submissions,
        )
        cache.ongoing_load_back = {7: ("node", "lock", "host_lock")}
        cache.tree_core = SimpleNamespace(finish_load_back=Mock())
        enqueued_at_unlock = []
        cache.dec_lock_ref = Mock(
            side_effect=lambda *_: enqueued_at_unlock.append(len(enqueued))
        )
        cache.dec_host_lock_ref = Mock(
            side_effect=lambda *_: enqueued_at_unlock.append(len(enqueued))
        )

        cache.loading_check(finish_count=1)

        self.assertTrue(submission.finished)
        self.assertEqual(enqueued_at_unlock, [num_layers, num_layers])
        self.assertEqual(cache.cache_controller.ack_load_queue, [])
        self.assertEqual(cache.ongoing_load_back, {})

    def test_shared_host_layout_load_back_releases_lease_at_submission(self):
        ledger = object.__new__(_SharedPageEnvelopeHostBacking)
        ledger.lock = threading.RLock()
        ledger._layout_condition = threading.Condition(ledger.lock)
        ledger._layout_users = 0
        ledger._layout_lease_state = _SharedPageEnvelopeHostBacking._LayoutLeaseState()
        ledger._compacting = False
        ledger._pending_transfer_events = {}

        num_layers = envs.SGLANG_HICACHE_LOAD_BACK_LAYER_WINDOW.get() + 4
        engine = L2TransferEngine("kernel")
        enqueued = []
        host = SimpleNamespace(
            layer_num=num_layers,
            prepare_transfer_indices=lambda host, device, backend: (host, device),
            load_to_device_per_layer_physical=lambda *args, **kwargs: enqueued.append(
                args[3]
            ),
        )
        transfer = L2Transfer(
            host, SimpleNamespace(), torch.arange(2), torch.arange(2, device="cuda")
        )

        with patch(
            "sglang.srt.mem_cache.l2_transfer.shared_host_layout_domains",
            return_value=[ledger],
        ):
            submission = engine.begin_host_to_device(
                [transfer], transfer_layer_id_max=num_layers
            )
            self.assertTrue(submission.finished)
            self.assertEqual(enqueued, list(range(num_layers)))
            self.assertEqual(ledger._layout_users, 0)
            self.assertEqual(ledger._layout_lease_state.depth, 0)
            submission.completion.finish_event.synchronize()

            with patch.object(
                engine, "_record_stream", side_effect=RuntimeError("record")
            ):
                with self.assertRaisesRegex(RuntimeError, "record"):
                    engine.begin_host_to_device(
                        [transfer], transfer_layer_id_max=num_layers
                    )
            self.assertEqual(ledger._layout_users, 0)
            self.assertEqual(ledger._layout_lease_state.depth, 0)


class TestSwaBackupAfterCompaction(unittest.TestCase):
    def test_backup_names_window_rows_by_owner_ids(self):
        # The copy translates them at submission, so a page move between the
        # backup's queueing and its submission cannot misdirect it.
        from sglang.srt.mem_cache.unified_cache.components.base import (
            CacheTransferPhase,
        )
        from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

        node = SimpleNamespace(
            component_data={
                ComponentType.FULL: SimpleNamespace(value=torch.tensor([3, 7])),
                ComponentType.SWA: SimpleNamespace(value=torch.tensor([103, 107])),
            },
            id=1,
        )
        component = SimpleNamespace(
            component_type=ComponentType.SWA,
            pool_name=PoolName.SWA,
            tree_core=SimpleNamespace(has_swa_host_pool=True),
            _collect_unbacked_swa_nodes=lambda n: [n],
            _unified_allocator=lambda: object(),
        )
        transfers = SWAComponent.build_hicache_transfers(
            component, node, CacheTransferPhase.BACKUP_HOST
        )
        torch.testing.assert_close(transfers[0].device_indices, torch.tensor([3, 7]))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDirectBackendTranslation(unittest.TestCase):
    def test_cpu_indices_translate_on_device_and_return_to_cpu(self):
        mapping = torch.tensor([0, 9, 6], device="cuda")

        def translate(ids):
            self.assertTrue(ids.is_cuda)
            return mapping[ids]

        transfer = L2Transfer(
            SimpleNamespace(),
            SimpleNamespace(device="cuda"),
            torch.tensor([0, 1]),
            torch.tensor([2, 1]),
            device_translate=translate,
        )
        result = L2TransferEngine._resolve_device_indices(transfer)
        self.assertEqual(result.device.type, "cpu")
        torch.testing.assert_close(result, torch.tensor([6, 9]))


class TestTriPoolAssembly(CustomTestCase):
    def test_swa_allocation_and_rollback_match_pool_id_ownership(self):
        """A static SWA stack loads and rolls back through the same allocator;
        a unified pool loads through its storage (`KVStorage.host_load_alloc`)."""
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler

        swa_allocator = SimpleNamespace(alloc=Mock(), free=Mock())
        composite = SimpleNamespace(
            swa_attn_allocator=swa_allocator,
            state_slots=SimpleNamespace(alloc=Mock(), free=Mock()),
        )
        params = SimpleNamespace(
            page_size=1,
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
            token_to_kv_pool_allocator=composite,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
        )
        memory = MagicMock(enable_unified_memory=False, hicache_size=0)
        host = MagicMock()
        with (
            patch.object(assembler, "get_memory", return_value=memory),
            patch.object(assembler, "_get_allocator_type", return_value="default"),
            patch.object(assembler, "build_kv_host_pool", return_value=host),
            patch.object(assembler, "build_mamba_host_pool", return_value=host),
            patch.object(assembler, "HybridCacheController"),
        ):
            group, _ = assembler.build_hybrid_mamba_swa_stack(
                params=params,
                full_kv_pool=object(),
                swa_kv_pool=object(),
                mamba_pool=SimpleNamespace(
                    get_device_pool_infos=lambda: (
                        DevicePoolInfo(
                            pool_name=PoolName.MAMBA,
                            indices_from_pool=PoolName.MAMBA,
                            layer_ids=(2,),
                            buffer_info=MambaStateBufferInfo(
                                temporal=torch.zeros(1, 2, 1),
                                conv=(torch.zeros(1, 2, 1),),
                            ),
                        ),
                    )
                ),
                full_layer_mapping={0: 0},
                swa_layer_mapping={1: 0},
                start_layer=0,
                load_cache_event=None,
                storage_backend=None,
            )
        entry = group.entry_map[PoolName.SWA]
        self.assertIs(entry.device_alloc_fn, swa_allocator.alloc)
        self.assertIs(entry.device_free_fn, swa_allocator.free)


if __name__ == "__main__":
    unittest.main()
