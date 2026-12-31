import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.pool_host import mla as mla_mod
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _make_split_info(
    *,
    num_layers: int = 3,
    pool_pages: int = 8,
    page_size: int = 16,
    index_page_size: int = 16,
    packed_fp8: bool = False,
    with_indexer: bool = True,
):
    k_width = 576 if packed_fp8 else 512
    v_width = 0 if packed_fp8 else 64
    native = MLASplitBuffers(
        k=torch.zeros(
            (num_layers, pool_pages, page_size, 1, k_width), dtype=torch.bfloat16
        ),
        v=torch.zeros(
            (num_layers, pool_pages, page_size, 1, v_width), dtype=torch.bfloat16
        ),
        index_k=(
            torch.zeros(
                (2, pool_pages, index_page_size, 1, 128), dtype=torch.bfloat16
            )
            if with_indexer
            else None
        ),
        index_scales=(
            torch.zeros((2, pool_pages, index_page_size, 1), dtype=torch.float32)
            if with_indexer
            else None
        ),
        index_layer_indices=(0, 2) if with_indexer else (),
        k_width=k_width,
        v_width=v_width,
        index_width=128,
    )
    info = MLABufferInfo(
        buffers=native,
        data_ptrs=None,
        layer_indices=tuple(range(num_layers)),
        device_layer_num=num_layers,
        page_size=page_size,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dim=k_width if packed_fp8 else 576,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        packed_fp8=packed_fp8,
        native_buffers=lambda: native,
    )
    return info, native


def _build_host_pool(
    info: MLABufferInfo,
    *,
    rank_in_group: int,
    world_size: int = 4,
    layout: str = "page_first_kv_split",
    dcp_size: int = 1,
    dedup_enabled: bool = True,
    chunk_pages: int = 2,
    reserve_mock=None,
    allocator_type: str = "default",
    storage_backend=None,
    draft_buffer_infos=(),
):
    fake_group = SimpleNamespace(
        rank_in_group=rank_in_group,
        ranks=list(range(world_size)),
        world_size=world_size,
        device_group=object(),
    )
    fake_memory = SimpleNamespace(hicache_storage_backend=storage_backend)
    reserve_cm = (
        mock.patch.object(mla_mod, "reserve_mla_split_host_memory", reserve_mock)
        if reserve_mock is not None
        else mock.patch.object(mla_mod, "reserve_mla_split_host_memory")
    )
    with (
        mock.patch.object(mla_mod, "_is_npu", True),
        mock.patch.object(
            mla_mod.envs.SGLANG_NPU_HICACHE_MLA_TP_DEDUP,
            "get",
            return_value=dedup_enabled,
        ),
        mock.patch.object(
            mla_mod.envs.SGLANG_NPU_HICACHE_MLA_BCAST_CHUNK_PAGES,
            "get",
            return_value=chunk_pages,
        ),
        mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        mock.patch(
            "sglang.srt.distributed.parallel_state.get_attn_tp_group",
            return_value=fake_group,
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_memory",
            return_value=fake_memory,
        ),
        reserve_cm,
    ):
        host = MLATokenToKVPoolHost(
            info,
            host_to_device_ratio=0,
            host_size=0,
            page_size=info.page_size,
            layout=layout,
            pin_memory=False,
            allocator_type=allocator_type,
            draft_buffer_infos=draft_buffer_infos,
            dcp_size=dcp_size,
            device_capacity_tokens=info.page_size * 8,
            start_layer=0,
            end_layer=info.device_layer_num,
            target_layer_num=info.device_layer_num,
            host_token_capacity=info.page_size * 8,
            io_backend="kernel_ascend",
        )
    # Build NPU bindings explicitly on CPU tensors for unit-test coverage.
    host._init_npu_transfer_bindings()
    return host


class TestNpuMlaTpDedup(unittest.TestCase):
    def test_host_memory_allocation_and_backup_skip_on_peer_ranks(self):
        for layout in ("page_first_kv_split", "layer_first_kv_split"):
            with self.subTest(layout=layout):
                info0, _ = _make_split_info()
                info1, _ = _make_split_info()
                reserve0 = mock.MagicMock()
                reserve1 = mock.MagicMock()

                root = _build_host_pool(
                    info0, rank_in_group=0, layout=layout, reserve_mock=reserve0
                )
                peer = _build_host_pool(
                    info1, rank_in_group=1, layout=layout, reserve_mock=reserve1
                )
                self.addCleanup(root.destroy)
                self.addCleanup(peer.destroy)

                self.assertTrue(root._mla_tp_dedup)
                self.assertFalse(root._is_mla_tp_dedup_peer)
                self.assertTrue(peer._mla_tp_dedup)
                self.assertTrue(peer._is_mla_tp_dedup_peer)

                # Rank 0 allocates full host buffers and reserves NPU host memory.
                reserve0.assert_called_once()
                self.assertGreater(root.k_buffer.numel(), 0)
                self.assertGreater(root.v_buffer.numel(), 0)
                self.assertGreater(root.index_k_buffer.numel(), 0)
                self.assertGreater(root.index_k_scale_buffer.numel(), 0)

                # Peer rank allocates 0 bytes and skips host memory reservation.
                reserve1.assert_not_called()
                self.assertEqual(peer.k_buffer.numel(), 0)
                self.assertEqual(peer.v_buffer.numel(), 0)
                self.assertEqual(peer.index_k_buffer.numel(), 0)
                self.assertEqual(peer.index_k_scale_buffer.numel(), 0)
                self.assertEqual(peer.get_mapping_lengths(), [])
                self.assertEqual(peer.get_contiguous_buf_infos(), ([], [], []))
                self.assertEqual(peer.get_hybrid_pool_buffer(), [])

                # Peer rank skips D2H backup completely.
                dev_idx = torch.arange(32, dtype=torch.int64)
                host_idx = torch.arange(32, dtype=torch.int64)
                transfer_fn_name = (
                    "transfer_kv_all_layer_kv_split_lf_pf"
                    if layout == "page_first_kv_split"
                    else "transfer_kv_all_layer_kv_split"
                )
                with mock.patch.object(mla_mod, transfer_fn_name, create=True) as d2h:
                    peer.backup_from_device_all_layer(
                        None, host_idx, dev_idx, io_backend="kernel_ascend"
                    )
                    d2h.assert_not_called()

    def test_disabled_when_dcp_enabled_or_world_size_one_or_flag_off(self):
        info, _ = _make_split_info()
        for kwargs in (
            dict(dcp_size=2, world_size=4, dedup_enabled=True),
            dict(dcp_size=1, world_size=1, dedup_enabled=True),
            dict(dcp_size=1, world_size=4, dedup_enabled=False),
        ):
            with self.subTest(**kwargs):
                pool = _build_host_pool(info, rank_in_group=1, **kwargs)
                self.addCleanup(pool.destroy)
                self.assertFalse(pool._mla_tp_dedup)
                self.assertGreater(pool.k_buffer.numel(), 0)

    def test_h2d_load_and_chunked_broadcast_byte_exact(self):
        for index_page_size, packed_fp8 in ((16, False), (8, False), (16, True)):
            with self.subTest(index_page_size=index_page_size, packed_fp8=packed_fp8):
                info0, native0 = _make_split_info(
                    index_page_size=index_page_size, packed_fp8=packed_fp8
                )
                info1, native1 = _make_split_info(
                    index_page_size=index_page_size, packed_fp8=packed_fp8
                )
                root = _build_host_pool(info0, rank_in_group=0, chunk_pages=2)
                peer = _build_host_pool(info1, rank_in_group=1, chunk_pages=2)
                self.addCleanup(root.destroy)
                self.addCleanup(peer.destroy)

                # Pick 5 non-contiguous device pages (> chunk_pages=2 -> 3 chunks).
                page_ids = [6, 1, 4, 0, 7]
                untouched = [2, 3, 5]
                ps = info0.page_size
                dev_indices = torch.cat(
                    [
                        torch.arange(p * ps, (p + 1) * ps, dtype=torch.int64)
                        for p in page_ids
                    ]
                )
                host_indices = torch.arange(len(dev_indices), dtype=torch.int64)

                # Fill rank-0 device buffers with deterministic payload during mock H2D.
                torch.manual_seed(42)
                expected_k = torch.randn_like(native0.k)
                expected_v = (
                    torch.randn_like(native0.v) if native0.v.numel() else native0.v
                )
                expected_ik = torch.randn_like(native0.index_k)
                expected_is = torch.randn_like(native0.index_scales)

                def fake_h2d(
                    *,
                    device_indices,
                    host_indices,
                    device_k,
                    device_v,
                    device_index_k=None,
                    device_index_k_scale=None,
                    page_size,
                    **kwargs,
                ):
                    pids = device_indices.reshape(-1, page_size)[:, 0] // page_size
                    if device_k.shape[-1] == native0.k.shape[-1]:
                        for p in pids.tolist():
                            device_k[0, p].copy_(expected_k[0, p])
                            if device_v is not None and device_v.numel() > 0:
                                device_v[0, p].copy_(expected_v[0, p])
                            if device_index_k is not None:
                                device_index_k[0, p].copy_(expected_ik[0, p])
                            if device_index_k_scale is not None:
                                device_index_k_scale[0, p].copy_(
                                    expected_is[0, p].unsqueeze(-1)
                                )
                    else:
                        for p in pids.tolist():
                            device_k[0, p].copy_(expected_ik[0, p])
                            if device_index_k_scale is not None:
                                device_index_k_scale[0, p].copy_(
                                    expected_is[0, p].unsqueeze(-1)
                                )

                wire: list[torch.Tensor] = []

                def bcast_send(tensor, src, group):
                    self.assertEqual(src, 0)
                    wire.append(tensor.clone())

                def bcast_recv(tensor, src, group):
                    self.assertEqual(src, 0)
                    tensor.copy_(wire.pop(0))

                with (
                    mock.patch.object(
                        mla_mod,
                        "transfer_kv_per_layer_kv_split_pf_lf",
                        side_effect=fake_h2d,
                        create=True,
                    ) as h2d_root,
                    mock.patch.object(
                        torch.distributed, "broadcast", side_effect=bcast_send
                    ),
                ):
                    root.load_to_device_per_layer(
                        None,
                        host_indices,
                        dev_indices,
                        layer_id=0,
                        io_backend="kernel_ascend",
                    )
                    self.assertGreaterEqual(h2d_root.call_count, 1)

                with (
                    mock.patch.object(
                        mla_mod,
                        "transfer_kv_per_layer_kv_split_pf_lf",
                        create=True,
                    ) as h2d_peer,
                    mock.patch.object(
                        torch.distributed, "broadcast", side_effect=bcast_recv
                    ),
                ):
                    peer.load_to_device_per_layer(
                        None,
                        host_indices,
                        dev_indices,
                        layer_id=0,
                        io_backend="kernel_ascend",
                    )
                    h2d_peer.assert_not_called()

                self.assertEqual(len(wire), 0)
                for p in page_ids:
                    torch.testing.assert_close(native1.k[0, p], expected_k[0, p])
                    if native1.v.numel() > 0:
                        torch.testing.assert_close(native1.v[0, p], expected_v[0, p])
                    torch.testing.assert_close(
                        native1.index_k[0, p], expected_ik[0, p]
                    )
                    torch.testing.assert_close(
                        native1.index_scales[0, p], expected_is[0, p]
                    )
                for p in untouched:
                    self.assertTrue(torch.all(native1.k[0, p] == 0))
                    self.assertTrue(torch.all(native1.index_k[0, p] == 0))

    def test_disabled_when_l3_storage_backend_configured(self):
        info, _ = _make_split_info()
        for kwargs in (
            dict(storage_backend="mooncake"),
            dict(storage_backend="file"),
            dict(allocator_type="mooncake"),
        ):
            with self.subTest(**kwargs):
                with mock.patch.object(
                    mla_mod, "get_storage_page_align", return_value=1
                ):
                    pool = _build_host_pool(
                        info,
                        rank_in_group=1,
                        allocator_type=kwargs.get("allocator_type", "default"),
                        storage_backend=kwargs.get("storage_backend"),
                    )
                self.addCleanup(pool.destroy)
                self.assertFalse(pool._mla_tp_dedup)
                self.assertGreater(pool.k_buffer.numel(), 0)

    def test_draft_pool_compatibility_is_rank_independent(self):
        info0, _ = _make_split_info(with_indexer=False)
        info1, _ = _make_split_info(with_indexer=False)
        for v_width, v_dtype, expect_compat in (
            (64, torch.bfloat16, True),
            (32, torch.bfloat16, False),
            (64, torch.float16, False),
        ):
            with self.subTest(
                v_width=v_width, v_dtype=v_dtype, expect_compat=expect_compat
            ):
                draft_native = MLASplitBuffers(
                    k=torch.zeros((1, 8, 16, 1, 512), dtype=torch.bfloat16),
                    v=torch.zeros((1, 8, 16, 1, v_width), dtype=v_dtype),
                    index_k=None,
                    index_scales=None,
                    index_layer_indices=(),
                    k_width=512,
                    v_width=v_width,
                    index_width=0,
                )
                draft_info = MLABufferInfo(
                    buffers=draft_native,
                    data_ptrs=None,
                    layer_indices=(0,),
                    device_layer_num=1,
                    page_size=16,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    kv_cache_dim=576,
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                    packed_fp8=False,
                    native_buffers=lambda dn=draft_native: dn,
                )
                root = _build_host_pool(
                    info0, rank_in_group=0, draft_buffer_infos=(draft_info,)
                )
                peer = _build_host_pool(
                    info1, rank_in_group=1, draft_buffer_infos=(draft_info,)
                )
                self.addCleanup(root.destroy)
                self.addCleanup(peer.destroy)
                self.assertEqual(
                    root._npu_draft_pool_compatible(draft_native), expect_compat
                )
                self.assertEqual(
                    peer._npu_draft_pool_compatible(draft_native), expect_compat
                )
                draft_layer = info0.device_layer_num
                if expect_compat:
                    self.assertIsNotNone(root._npu_layer_bindings[draft_layer])
                    self.assertIsNotNone(peer._npu_layer_bindings[draft_layer])
                else:
                    self.assertIsNone(root._npu_layer_bindings[draft_layer])
                    self.assertIsNone(peer._npu_layer_bindings[draft_layer])

    def test_runtime_storage_attachment_rejected_for_dedup_host_pool(self):
        from sglang.srt.mem_cache.pool_host.group import PoolEntry
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        info, _ = _make_split_info(with_indexer=False)
        peer = _build_host_pool(info, rank_in_group=1)
        self.addCleanup(peer.destroy)
        self.assertTrue(peer._mla_tp_dedup)

        entry = PoolEntry(
            name="main",
            host_pool=peer,
            device_pool=None,
            layer_mapper=lambda layer: layer,
            is_primary_index_anchor=True,
        )
        controller = SimpleNamespace(
            storage_backend=None,
            write_policy="write_through",
            mem_pool_host=SimpleNamespace(entries=[entry]),
            attach_storage_backend=mock.MagicMock(),
        )
        cache = SimpleNamespace(
            cache_controller=controller,
            enable_storage=False,
            host_memory_mode="normal",
            prefetch_stop_policy="best_effort",
            write_through_threshold=1,
            is_write_back=False,
        )
        attachment = StorageAttachment(cache)
        ok, msg = attachment.attach(
            storage_backend="mooncake",
            served_model_name="test-model",
        )
        self.assertFalse(ok)
        self.assertIn("TP-deduplicated", msg)
        controller.attach_storage_backend.assert_not_called()

    def test_l2_transfer_record_stream_tracks_npu_indices(self):
        fake_stream = object()
        fake_idx = mock.MagicMock()
        fake_idx.is_cuda = False
        fake_idx.device = SimpleNamespace(type="npu")
        transfer = L2Transfer(
            host_pool=None,
            device_pool=None,
            host_indices=fake_idx,
            device_indices=fake_idx,
        )
        L2TransferEngine._record_stream([transfer], fake_stream)
        self.assertEqual(fake_idx.record_stream.call_count, 2)
        fake_idx.record_stream.assert_called_with(fake_stream)


if __name__ == "__main__":
    unittest.main()
