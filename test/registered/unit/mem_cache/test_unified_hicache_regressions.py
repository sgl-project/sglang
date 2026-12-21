"""Host reloads must preserve ID domains, allocation ownership, and stream order."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _split_hicache_size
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


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestCakeNvfp4L2RoundTrip(unittest.TestCase):
    def test_copy_preserves_nvfp4_pages(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.deepseek_v4_buffer_info import DSV4PagedBufferInfo
        from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

        kv_layout = KVLayout.V4_NVFP4
        for page_slots in (4 * kv_layout.tile_size, 16 * kv_layout.tile_size):
            for io_backend, layout in (
                ("direct", "layer_first"),
                ("direct", "page_first_direct"),
                ("kernel", "layer_first"),
                ("kernel", "page_first"),
            ):
                with self.subTest(
                    page_slots=page_slots, io_backend=io_backend, layout=layout
                ):
                    page_bytes = kv_layout.page_bytes(page_slots)
                    _, scale_base, _ = kv_layout.row_addressing(page_slots)
                    device_page_count, host_page_count = 6, 5
                    src_pages, host_pages, dst_pages = [4, 1], [3, 0], [5, 2]

                    # Give every device page and layer distinct payload and
                    # scale bytes so a truncated or misplaced copy cannot pass.
                    offsets = torch.arange(page_bytes, device="cuda")
                    rows = torch.arange(device_page_count, device="cuda")[:, None]
                    buffers = [
                        torch.where(
                            offsets < scale_base,
                            3 * offsets + 17 * rows + 7 * layer,
                            5 * offsets + 29 * rows + 11 * layer,
                        ).to(torch.uint8)
                        for layer in range(2)
                    ]
                    native = DSV4PagedBufferInfo.from_buffers(
                        buffers, page_slots=page_slots, layout=kv_layout.value
                    )
                    host_pool = DeepSeekV4PagedHostPool(
                        pool_name=str(PoolName.SWA),
                        device_buffers=list(native.buffers),
                        item_bytes=native.page_bytes,
                        num_host_pages=host_page_count,
                        slot_page_size=native.page_slots,
                        layout=layout,
                        page_aligned_only=True,
                    )
                    expected_device = [buf.cpu() for buf in buffers]
                    expected_host = torch.full(
                        (host_page_count, len(buffers), page_bytes),
                        0xA5,
                        dtype=torch.uint8,
                    )
                    try:
                        for page in range(host_page_count):
                            host_pool.set_from_flat_data_page(
                                page * page_slots, expected_host[page].flatten()
                            )

                        def slots(pages, device):
                            return (
                                torch.tensor(pages, device=device)[:, None] * page_slots
                                + torch.arange(page_slots, device=device)
                            ).flatten()

                        # Match the controller's index placement. Its staged
                        # kernel write-back keeps only host indices on CPU.
                        index_device = "cuda" if io_backend == "kernel" else "cpu"
                        backup_host_device = (
                            "cpu" if host_pool.can_use_write_back_jit else index_device
                        )
                        engine = L2TransferEngine(io_backend)
                        backup = engine.submit_device_to_host(
                            [
                                L2Transfer(
                                    host_pool,
                                    None,
                                    slots(host_pages, backup_host_device),
                                    slots(src_pages, index_device),
                                )
                            ]
                        )
                        backup.finish_event.synchronize()
                        for layer, expected in enumerate(expected_device):
                            expected_host[host_pages, layer] = expected[src_pages]
                        actual_host = torch.stack(
                            [
                                host_pool.get_data_page(page * page_slots).view(
                                    len(buffers), page_bytes
                                )
                                for page in range(host_page_count)
                            ]
                        )
                        torch.testing.assert_close(
                            actual_host, expected_host, rtol=0, atol=0
                        )

                        restore = engine.submit_host_to_device(
                            [
                                L2Transfer(
                                    host_pool,
                                    None,
                                    slots(host_pages, index_device),
                                    slots(dst_pages, index_device),
                                )
                            ],
                            transfer_layer_id_max=len(buffers),
                        )
                        restore.finish_event.synchronize()
                        for buffer, expected in zip(
                            buffers, expected_device, strict=True
                        ):
                            expected[dst_pages] = expected[src_pages].clone()
                            torch.testing.assert_close(
                                buffer.cpu(), expected, rtol=0, atol=0
                            )
                    finally:
                        host_pool.destroy()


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
