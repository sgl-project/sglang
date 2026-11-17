"""Unit tests for HiCache staged write-back host-pool dispatch."""

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import CacheOperation, HiCacheController
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache import l2_transfer as transfer_module
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _StagedPrefetch,
)
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.mha import (
    AsymmetricMHATokenToKVPoolHost,
    HiSparseMHATokenToKVPoolHost,
    MHATokenToKVPoolHost,
)
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


def _window_hit(req):
    """The one window's ``Req.window_host_hit_lengths`` entry, read off a
    stand-in request."""
    from sglang.srt.managers.req import Req

    return max(Req.window_host_hit_lengths.fget(req).values(), default=0)


register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MHA_POOL_HOST_MODULE = "sglang.srt.mem_cache.pool_host.mha"
MLA_POOL_HOST_MODULE = "sglang.srt.mem_cache.pool_host.mla"


def _indices(start: int, end: int) -> torch.Tensor:
    return torch.arange(start, end, dtype=torch.int64)


def _cpu_jit_one_layer_mla_copy(
    *,
    cache_dst,
    cache_src,
    indices_dst,
    indices_src,
    **_,
):
    indices_dst = indices_dst.to(dtype=torch.int64, device="cpu")
    indices_src = indices_src.to(dtype=torch.int64, device="cpu")
    cache_dst[indices_dst] = cache_src[indices_src]


def _cpu_per_layer_pf_lf_copy(
    *,
    src,
    dst,
    src_indices,
    dst_indices,
    layer_id,
    **_,
):
    src_indices = src_indices.to(dtype=torch.int64, device="cpu")
    dst_indices = dst_indices.to(dtype=torch.int64, device="cpu")
    dst[dst_indices] = src[src_indices, layer_id]


def _host_group_stub(captured, *, can_use_write_back_jit: bool) -> SimpleNamespace:
    class FakeHostPool(MHATokenToKVPoolHost):
        size_per_token = 2

        def backup_from_device_all_layer(
            self, device_pool, host_indices, device_indices, io_backend
        ):
            captured.append(host_indices)

    entries = [
        PoolEntry(
            name=name,
            host_pool=FakeHostPool.__new__(FakeHostPool),
            device_pool=None,
            layer_mapper=lambda layer_id: layer_id,
            is_primary_index_anchor=name == PoolName.KV,
        )
        for name in (PoolName.KV, PoolName.SWA, PoolName.DEEPSEEK_V4_C4)
    ]
    return SimpleNamespace(
        layout="page_first",
        can_use_write_back_jit=can_use_write_back_jit,
        supports_per_pool_backup_indices=False,
        anchor_entry=entries[0],
        entry_map={entry.name: entry for entry in entries},
    )


class _FakeEvent:
    def __init__(self, enable_timing=False):
        self.enable_timing = enable_timing

    def record(self):
        pass

    def wait(self, stream):
        pass


class _FakeDeviceModule:
    Event = _FakeEvent

    @staticmethod
    def Stream():
        return object()

    @staticmethod
    @contextmanager
    def stream(stream):
        yield


class TestHiCacheStagedWriteBackDispatch(CustomTestCase):
    def setUp(self):
        transfer_module._timing_events_supported.cache_clear()
        self.addCleanup(transfer_module._timing_events_supported.cache_clear)

    @staticmethod
    def _start_writing(controller):
        with mock.patch.object(transfer_module, "device_module", _FakeDeviceModule):
            controller.l2_transfer_engine = L2TransferEngine("kernel")
            controller.start_writing()

    def test_hybrid_load_forwards_merged_pool_transfers(self):
        transfer = PoolTransfer(
            name=PoolName.SWA,
            host_indices=_indices(0, 2),
            device_indices=_indices(2, 4),
            keys=["page-key"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        op = CacheOperation(_indices(0, 4), _indices(4, 8), 7)
        op.pool_transfers = [transfer]
        controller = mock.Mock(spec=HybridCacheController)
        controller.is_kv_sharded = False
        controller.load_queue = [op, op]
        controller.layer_done_counter = mock.MagicMock()
        controller.layer_done_counter.update_producer.return_value = 0
        controller._move_op_indices.side_effect = lambda op: (
            op.host_indices,
            op.device_indices,
            op.pool_transfers,
        )
        controller.mem_pool_host = _host_group_stub([], can_use_write_back_jit=False)
        controller.mem_pool_device_allocator = mock.Mock()
        controller.kv_storage = None
        controller._l2_transfers.side_effect = lambda *args, **kwargs: (
            HybridCacheController._l2_transfers(controller, *args, **kwargs)
        )
        controller._l2_load_transfers.side_effect = lambda *args: (
            HybridCacheController._l2_load_transfers(controller, *args)
        )
        controller._num_tokens_by_pool.return_value = {}
        controller._transfer_num_bytes.return_value = 0
        controller.l2_transfer_engine = mock.Mock()
        controller.load_fence_stream = None
        completion = SimpleNamespace(
            start_event=object(), finish_event=object(), timing_enabled=False
        )
        controller.l2_transfer_engine.submit_host_to_device.return_value = completion
        controller.transfer_layer_id_max = 2
        controller.ack_load_queue = []

        self.assertEqual(HybridCacheController.start_loading(controller), 0)

        merged_op = controller._move_op_indices.call_args.args[0]
        merged_transfer = merged_op.pool_transfers[0]
        self.assertEqual(merged_transfer.host_indices.tolist(), [0, 1, 0, 1])
        self.assertEqual(merged_transfer.keys, ["page-key", "page-key"])
        self.assertEqual(merged_transfer.hit_policy, PoolHitPolicy.TRAILING_PAGES)
        controller._l2_load_transfers.assert_called_once()
        l2_transfers = (
            controller.l2_transfer_engine.submit_host_to_device.call_args.args[0]
        )
        self.assertEqual(len(l2_transfers), 2)
        self.assertEqual(l2_transfers[1].host_indices.tolist(), [0, 1, 0, 1])
        self.assertEqual(
            len(
                HybridCacheController._l2_transfers(
                    controller, _indices(0, 0), _indices(0, 0), [merged_transfer]
                )
            ),
            1,
        )
        controller._num_tokens_by_pool.assert_called_once_with(merged_op)
        self.assertEqual(controller.ack_load_queue[0].node_ids, [7, 7])

    def _hybrid_load_controller(self):
        entries = {}
        for name in (PoolName.KV, PoolName.SWA, PoolName.DRAFT):
            host_pool = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
            host_pool.load_to_device_per_layer = mock.Mock()
            entries[name] = PoolEntry(
                name=name,
                host_pool=host_pool,
                device_pool=object(),
                layer_mapper=lambda layer_id: layer_id,
            )
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.mem_pool_host = SimpleNamespace(
            anchor_entry=entries[PoolName.KV], entry_map=entries
        )
        controller.mem_pool_device_allocator = object()
        controller.kv_storage = None
        controller.load_queue = []
        return controller

    def test_swa_restore_skips_only_empty_draft(self):
        for full_tokens in (0, 64):
            with self.subTest(full_tokens=full_tokens):
                controller = self._hybrid_load_controller()
                full_host = _indices(0, full_tokens)
                full_device = _indices(256, 256 + full_tokens)
                swa_host, swa_device = _indices(0, 64), _indices(128, 192)
                controller.load(
                    full_host,
                    device_indices=full_device,
                    extra_pools=[
                        PoolTransfer(
                            PoolName.SWA,
                            host_indices=swa_host,
                            device_indices=swa_device,
                        ),
                        PoolTransfer(PoolName.DRAFT, indices_from_pool=PoolName.KV),
                    ],
                )
                op = controller.load_queue[0]
                transfers = controller._l2_load_transfers(
                    op.host_indices, op.device_indices, op.pool_transfers
                )
                expected = {PoolName.SWA: (swa_host, swa_device)}
                if full_tokens:
                    expected.update(
                        {
                            PoolName.KV: (full_host, full_device),
                            PoolName.DRAFT: (full_host, full_device),
                        }
                    )
                self.assertEqual(len(transfers), len(expected))
                completed = mock.Mock()
                with mock.patch.object(
                    transfer_module, "device_module", _FakeDeviceModule
                ):
                    L2TransferEngine("kernel").submit_host_to_device(
                        transfers, transfer_layer_id_max=2, on_layer_done=completed
                    )
                self.assertEqual(completed.call_args_list, [mock.call(0), mock.call(1)])
                for name, entry in controller.mem_pool_host.entry_map.items():
                    copies = entry.host_pool.load_to_device_per_layer.call_args_list
                    if name not in expected:
                        self.assertEqual(copies, [])
                        continue
                    self.assertEqual([copy.args[3] for copy in copies], [0, 1])
                    for copy in copies:
                        self.assertIs(copy.args[1], expected[name][0])
                        self.assertIs(copy.args[2], expected[name][1])

    def test_mismatched_auxiliary_transfer_is_not_silently_dropped(self):
        controller = self._hybrid_load_controller()
        empty = _indices(0, 0)
        for host_tokens, device_tokens in ((0, 1), (1, 0)):
            with self.subTest(host_tokens=host_tokens, device_tokens=device_tokens):
                transfer = PoolTransfer(
                    PoolName.DRAFT,
                    host_indices=_indices(0, host_tokens),
                    device_indices=_indices(0, device_tokens),
                )
                self.assertEqual(
                    len(controller._l2_transfers(empty, empty, [transfer])), 1
                )

    def test_unresolved_auxiliary_transfer_still_fails(self):
        controller = self._hybrid_load_controller()
        empty = _indices(0, 0)
        with self.assertRaisesRegex(ValueError, "Unresolved L2 transfer"):
            controller._l2_transfers(empty, empty, [PoolTransfer(PoolName.DRAFT)])

    def _short_swa_tail_pipeline(self, swa_page_size: int) -> BufferModePipeline:
        """Pipeline holding one staged span [2, 8) whose 4-slot trailing SWA
        window outruns the splice left by a device prefix of 6."""
        handle = CacheRequestHandle("r", 0)
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = mock.Mock(page_size=swa_page_size)
        pipeline._cache.components = {}
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA,
            component_type=ComponentType.SWA,
            full_window_pages=1,
        )
        pipeline._further_window_components = ()
        pipeline._cache.cache_controller.mem_pool_host.entry_map = {
            PoolName.SWA: SimpleNamespace(
                host_pool=SimpleNamespace(page_size=swa_page_size)
            )
        }
        pipeline.release_staged_hold = mock.Mock(return_value=True)
        pipeline.staged_prefetches = {
            handle: _StagedPrefetch(
                request=handle,
                key_tokens=array("q", range(8)),
                extra_key=None,
                cache_salt=None,
                matched_len=2,
                num_tokens=6,
                occupied_tokens=6,
                host_indices=_indices(0, 6),
                aux_xfers=[
                    PoolTransfer(
                        name=PoolName.SWA,
                        host_indices=_indices(0, 4),
                    )
                ],
                hash_values=[],
                operation_id=1,
            )
        }
        return pipeline

    def test_short_staged_swa_tail_keeps_complete_window(self):
        """Logical SWA coverage survives pruning resident rows from H2D."""
        handle = CacheRequestHandle("r", 0)
        for page_size in (2, 4):
            for resident_prefix in (False, True):
                with self.subTest(page_size=page_size, resident_prefix=resident_prefix):
                    pipeline = self._short_swa_tail_pipeline(swa_page_size=page_size)
                    tree = pipeline._cache.tree_core
                    tree.is_eagle = False
                    tree.match_full_device_prefix.return_value = (6, 1, 6)
                    tree.collect_full_device_indices.return_value = _indices(0, 6)
                    tree.swa_tombstone_ranges.return_value = (
                        [] if resident_prefix else [(4, 6)]
                    )
                    req = SimpleNamespace(
                        rid="r",
                        cache_request_handle=handle,
                        prefix_len=0,
                        bidir_prefix_len=-1,
                        kv=ReqKvInfo(cache_protected_len=0),
                    )
                    self.assertTrue(pipeline.prepare_staged_prefetch(req))
                    self.assertEqual(req.host_hit_length, 2)
                    self.assertEqual(
                        _window_hit(req),
                        2 if resident_prefix else 4,
                    )
                    window = req.staged_prefetch_plan.windows[ComponentType.SWA]
                    self.assertEqual((window.start, window.end), (4, 8))
                    pipeline.release_staged_hold.assert_not_called()

    def test_packed_draft_load_is_flattened_into_l2_transfers(self):
        host_pool = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
        host_pool.load_to_device_per_layer = mock.Mock()
        controller = HybridCacheController.__new__(HybridCacheController)
        entry = PoolEntry(
            name=PoolName.KV,
            host_pool=host_pool,
            device_pool=mock.sentinel.target_device_pool,
            layer_mapper={0: 0, 1: 1, 2: 2}.get,
            is_primary_index_anchor=True,
            packed_draft_device_pools=(mock.sentinel.draft_device_pool,),
        )
        controller.mem_pool_host = SimpleNamespace(
            anchor_entry=entry,
            entry_map={entry.name: entry},
        )
        controller.transfer_layer_id_max = 2

        self.assertEqual(
            len(controller._l2_transfers(_indices(0, 2), _indices(2, 4))), 1
        )
        transfers = controller._l2_load_transfers(_indices(0, 2), _indices(2, 4))

        self.assertEqual(len(transfers), 2)
        self.assertFalse(transfers[0].is_draft)
        self.assertTrue(transfers[1].is_draft)
        with mock.patch.object(transfer_module, "device_module", _FakeDeviceModule):
            L2TransferEngine("kernel").submit_host_to_device(
                transfers, transfer_layer_id_max=2
            )
        self.assertEqual(
            [
                call.args[3]
                for call in host_pool.load_to_device_per_layer.call_args_list
            ],
            [0, 2, 1],
        )
        self.assertIs(
            host_pool.load_to_device_per_layer.call_args_list[1].args[0],
            mock.sentinel.draft_device_pool,
        )
        self.assertTrue(
            host_pool.load_to_device_per_layer.call_args_list[1].kwargs["is_draft"]
        )

    def test_mixed_staged_write_resolves_indices_per_pool(self):
        anchor_host_pool = SimpleNamespace(can_use_write_back_jit=True)
        extra_host_pool = SimpleNamespace(can_use_write_back_jit=False)
        anchor_entry = PoolEntry(
            name=PoolName.KV,
            host_pool=anchor_host_pool,
            device_pool=None,
            layer_mapper=lambda layer_id: layer_id,
            is_primary_index_anchor=True,
        )
        extra_entry = PoolEntry(
            name=PoolName.SWA,
            host_pool=extra_host_pool,
            device_pool=None,
            layer_mapper=lambda layer_id: layer_id,
        )
        host_group = SimpleNamespace(
            layout="page_first",
            can_use_write_back_jit=False,
            supports_per_pool_backup_indices=True,
            anchor_entry=anchor_entry,
            entry_map={PoolName.KV: anchor_entry, PoolName.SWA: extra_entry},
        )
        transfer = PoolTransfer(
            name=PoolName.SWA,
            host_indices=_indices(4, 6),
            device_indices=_indices(6, 8),
        )
        op = CacheOperation(
            host_indices=_indices(0, 2),
            device_indices=_indices(2, 4),
            node_id=1,
            pool_transfers=[transfer],
        )
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.io_backend = "kernel"
        controller.mem_pool_host = host_group
        controller.move_indices = mock.Mock(
            return_value=(mock.sentinel.host_indices, mock.sentinel.device_indices)
        )

        host_indices, device_indices, pool_transfers = controller._move_write_operation(
            op
        )

        self.assertIs(host_indices, op.host_indices)
        self.assertIs(device_indices, op.device_indices)
        controller.move_indices.assert_called_once_with(
            transfer.host_indices, transfer.device_indices
        )
        self.assertIs(pool_transfers[0].host_indices, mock.sentinel.host_indices)
        self.assertIs(pool_transfers[0].device_indices, mock.sentinel.device_indices)

    def test_mha_load_block_quota_needs_a_jit_layout(self):
        """SGLANG_HICACHE_LOAD_BLOCK_QUOTA sets the CTA quota of the per-layer JIT
        load for layer_first / page_first pools whose JIT kernel builds at that
        quota; anything else, including pools whose load is an AOT kernel, keeps
        the stock quota."""
        quota_env = envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA

        def resolve(
            *,
            quota,
            layout="page_first",
            jit=True,
            builds=True,
            pool_cls=MHATokenToKVPoolHost,
        ):
            host = pool_cls.__new__(pool_cls)
            host.layout, host.can_use_jit = layout, jit
            host.page_size, host.element_dim, host.dtype = 64, 512, torch.bfloat16
            with (
                quota_env.override(quota),
                mock.patch(f"{MHA_POOL_HOST_MODULE}._is_cuda", True),
                mock.patch(
                    f"{MHA_POOL_HOST_MODULE}.can_use_hicache_jit_kernel",
                    return_value=builds,
                ) as can_use,
                mock.patch(
                    f"{MHA_POOL_HOST_MODULE}.use_hicache_tma_kernel",
                    return_value=True,
                ),
            ):
                return host._resolve_load_block_quota(), can_use

        quota, can_use = resolve(quota=8)
        self.assertEqual(quota, 8)
        can_use.assert_called_once_with(page_size=64, element_size=1024, block_quota=8)
        self.assertEqual(resolve(quota=8, layout="layer_first")[0], 8)
        for kwargs in (
            dict(quota=None),
            dict(quota=8, layout="page_unified"),
            dict(quota=8, jit=False),
            dict(quota=8, builds=False),
            dict(quota=8, layout="layer_first", pool_cls=HiSparseMHATokenToKVPoolHost),
            dict(quota=8, pool_cls=AsymmetricMHATokenToKVPoolHost),
        ):
            with self.subTest(**kwargs):
                self.assertIsNone(resolve(**kwargs)[0])
        with self.assertRaisesRegex(ValueError, "positive CTA count"):
            resolve(quota=0)

    def test_mla_all_layer_load_fallback_restores_target_and_draft_rows(self):
        """AOT H2D batching regresses latency; fallback must preserve target/draft KV."""

        def build_host(layout, backend, dcp_size, sharded):
            target_ids = (1, 3) if sharded else (0, 1)
            device_layer_num = 4 if sharded else 2
            target_buffers = tuple(
                torch.empty((16, 1, 4), dtype=torch.float32) for _ in target_ids
            )
            draft_buffers = (torch.empty((16, 1, 4), dtype=torch.float32),)

            def buffer_info(buffers, layer_indices, layer_num):
                return MLABufferInfo(
                    buffers=buffers,
                    data_ptrs=torch.tensor(
                        [buffer.data_ptr() for buffer in buffers], dtype=torch.uint64
                    ),
                    layer_indices=layer_indices,
                    device_layer_num=layer_num,
                    page_size=1,
                    kv_lora_rank=4,
                    qk_rope_head_dim=0,
                    kv_cache_dim=4,
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                )

            host = MLATokenToKVPoolHost(
                buffer_info(target_buffers, target_ids, device_layer_num),
                host_to_device_ratio=1,
                host_size=0,
                page_size=dcp_size,
                layout=layout,
                pin_memory=False,
                device="cpu",
                dcp_size=dcp_size,
                dcp_rank=dcp_size - 1,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=device_layer_num,
                target_layer_num=len(target_ids),
                layer_shard_enabled=sharded,
                draft_buffer_infos=(buffer_info(draft_buffers, (0,), 1),),
                host_token_capacity=16,
                io_backend=backend,
            )
            self.addCleanup(host.destroy)
            return host

        for layout, backend, use_jit in (
            ("layer_first", "kernel", False),
            ("page_first", "kernel", False),
            ("page_first", "kernel", True),
            ("page_first_direct", "direct", False),
        ):
            for dcp_size in (1, 2):
                for sharded in (False, True):
                    with self.subTest(
                        layout=layout, jit=use_jit, dcp=dcp_size, sharded=sharded
                    ):
                        host = build_host(layout, backend, dcp_size, sharded)
                        host.can_use_jit = use_jit
                        data = torch.arange(16 * 3 * 4, dtype=torch.float32)
                        host_data = data.reshape(16, 3, 1, 4)
                        if layout == "layer_first":
                            host.kv_buffer.copy_(host_data.transpose(0, 1))
                        elif layout == "page_first":
                            host.kv_buffer.copy_(host_data)
                        else:
                            host.kv_buffer.copy_(host_data.unsqueeze(2))
                        for device_layer in host.device_kv_buffers:
                            device_layer.fill_(-1)

                        def copy_direct_pf_lf(
                            *,
                            src_ptrs,
                            dst_ptrs,
                            src_indices,
                            dst_indices,
                            layer_id,
                            **_,
                        ):
                            dst_ptrs[0][dst_indices] = src_ptrs[0][
                                src_indices, layer_id, 0
                            ]

                        def copy_lf_lf(*, src, dst, src_indices, dst_indices, **_):
                            dst[dst_indices] = src[src_indices]

                        with (
                            mock.patch(
                                f"{MLA_POOL_HOST_MODULE}.transfer_kv_per_layer_mla",
                                side_effect=copy_lf_lf,
                                create=True,
                            ),
                            mock.patch(
                                f"{MLA_POOL_HOST_MODULE}.transfer_kv_all_layer_mla",
                                side_effect=AssertionError(
                                    "AOT H2D must use the per-layer fallback"
                                ),
                                create=True,
                            ),
                            mock.patch(
                                f"{MLA_POOL_HOST_MODULE}.jit_transfer_hicache_one_layer_mla",
                                side_effect=_cpu_jit_one_layer_mla_copy,
                            ),
                            mock.patch(
                                f"{MLA_POOL_HOST_MODULE}.transfer_kv_per_layer_mla_pf_lf",
                                side_effect=_cpu_per_layer_pf_lf_copy,
                                create=True,
                            ),
                            mock.patch(
                                f"{MLA_POOL_HOST_MODULE}.transfer_kv_per_layer_direct_pf_lf",
                                side_effect=copy_direct_pf_lf,
                                create=True,
                            ),
                        ):
                            host.load_to_device_all_layer(
                                object(), _indices(0, 8), _indices(8, 16), backend
                            )

                        # Both ranks own physical host rows 0..8/dcp_size.
                        # Translating twice shrinks this range and changes dst rows.
                        count = 8 // dcp_size
                        for layer_id, device_layer in enumerate(host.device_kv_buffers):
                            expected = torch.full_like(device_layer, -1)
                            expected[count : 2 * count] = data.reshape(16, 3, 1, 4)[
                                :count, layer_id
                            ]
                            self.assertTrue(torch.equal(device_layer, expected))

    def test_write_back_jit_hybrid_write_keeps_extra_host_indices_on_cpu(self):
        captured = []

        controller = HybridCacheController.__new__(HybridCacheController)
        controller.write_queue = [
            CacheOperation(
                host_indices=_indices(0, 4),
                device_indices=_indices(4, 8),
                node_id=1,
                pool_transfers=[
                    PoolTransfer(
                        name=PoolName.DEEPSEEK_V4_C4,
                        host_indices=_indices(0, 4),
                        device_indices=_indices(4, 8),
                    )
                ],
            )
        ]
        controller.io_backend = "kernel"
        controller.mem_pool_host = _host_group_stub(
            captured, can_use_write_back_jit=True
        )
        controller.mem_pool_device = None
        controller.mem_pool_device_allocator = mock.Mock()
        controller.kv_storage = None
        controller.ack_write_queue = []
        controller.write_fence_stream = None
        controller.move_hybrid_indices = mock.Mock(
            side_effect=AssertionError(
                "write-back JIT kernel write should not move indices"
            )
        )

        self._start_writing(controller)

        controller.move_hybrid_indices.assert_not_called()
        self.assertEqual([indices.device.type for indices in captured], ["cpu", "cpu"])

    def _chain_write_controller(self, captured):
        """A hybrid controller over a real HostPoolGroup whose KV pool records
        every backup it receives."""

        class ChainHostPool:
            def prepare_transfer_indices(self, host, device, backend):
                return host, device

            def backup_from_device_all_layer_physical(self, *args):
                self.backup_from_device_all_layer(*args)

            layout = "page_first"
            page_size = 4
            device = "cpu"
            size = 64
            logical_size = 64
            size_per_token = 2
            can_use_write_back_jit = True

            def __init__(self):
                self.next_free = 0

            def alloc(self, need_size):
                start = self.next_free
                self.next_free += need_size
                return _indices(start, start + need_size)

            def backup_from_device_all_layer(
                self, device_pool, host_indices, device_indices, io_backend
            ):
                captured.append((host_indices, device_indices))

        controller = HybridCacheController.__new__(HybridCacheController)
        controller.write_queue = []
        controller.io_backend = "kernel"
        controller.mem_pool_host = HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName.KV,
                    host_pool=ChainHostPool(),
                    device_pool=None,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=True,
                )
            ]
        )
        controller.mem_pool_device = None
        controller.mem_pool_device_allocator = mock.Mock()
        controller.kv_storage = None
        controller.ack_write_queue = []
        controller.write_fence_stream = None
        with mock.patch.object(transfer_module, "device_module", _FakeDeviceModule):
            controller.l2_transfer_engine = L2TransferEngine("kernel")
        return controller

    def test_hybrid_write_without_flush_merges_chain_into_one_submit(self):
        captured = []
        controller = self._chain_write_controller(captured)

        with mock.patch.object(transfer_module, "device_module", _FakeDeviceModule):
            first = controller.write(_indices(4, 8), node_id=1, flush=False)
            second = controller.write(_indices(12, 16), node_id=2, flush=False)
            self.assertEqual(len(controller.write_queue), 2)
            self.assertEqual(captured, [])
            self.assertEqual(controller.ack_write_queue, [])

            controller.start_writing()
            # Flushing a drained queue must not submit another copy or ack.
            controller.start_writing()

        self.assertEqual(controller.write_queue, [])
        self.assertEqual(len(captured), 1)
        host_indices, device_indices = captured[0]
        self.assertEqual(host_indices.tolist(), torch.cat([first, second]).tolist())
        self.assertEqual(
            device_indices.tolist(), list(range(4, 8)) + list(range(12, 16))
        )
        self.assertEqual(len(controller.ack_write_queue), 1)
        self.assertEqual(controller.ack_write_queue[0].node_ids, [1, 2])
        self.assertEqual(controller.ack_write_queue[0].num_tokens, 8)

    def test_write_copy_waits_for_queued_forwards(self):
        # Under overlap scheduling a finished request is cached while the next
        # forward still writes its last token's KV; the D2H copy must start
        # after that forward, or the host keeps a half-written token.
        events = []

        class RecordingStream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                events.append(f"{self.name} waits {other.name}")

        controller = self._chain_write_controller(events)
        controller.l2_transfer_engine.device_to_host_stream = RecordingStream("d2h")
        controller.write_fence_stream = RecordingStream("forward")

        with mock.patch.object(transfer_module, "device_module", _FakeDeviceModule):
            controller.write(_indices(4, 8), node_id=1)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], "d2h waits forward")
        # Then the write's one copy, of the node's device slots.
        self.assertEqual(events[1][1].tolist(), [4, 5, 6, 7])

    def test_write_back_jit_cache_controller_keeps_host_indices_on_cpu(self):
        captured = {}

        class FakeHostPool(MHATokenToKVPoolHost):
            layout = "page_first"
            can_use_write_back_jit = True
            size_per_token = 2

            def backup_from_device_all_layer(
                self, device_pool, host_indices, device_indices, io_backend
            ):
                captured["host_indices"] = host_indices

        controller = HiCacheController.__new__(HiCacheController)
        controller.write_queue = [
            CacheOperation(
                host_indices=_indices(0, 4),
                device_indices=_indices(4, 8),
                node_id=1,
            )
        ]
        controller.io_backend = "kernel"
        controller.mem_pool_host = FakeHostPool.__new__(FakeHostPool)
        controller.mem_pool_device = None
        controller.mem_pool_device_allocator = mock.Mock()
        controller.kv_storage = None
        controller.device = "cuda"
        controller.ack_write_queue = []
        controller.write_fence_stream = None
        controller.move_indices = mock.Mock(
            side_effect=AssertionError(
                "write-back JIT kernel write should not move indices"
            )
        )

        self._start_writing(controller)

        controller.move_indices.assert_not_called()
        self.assertEqual(captured["host_indices"].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
