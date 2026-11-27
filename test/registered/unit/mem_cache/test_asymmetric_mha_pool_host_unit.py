"""Unit tests for asymmetric MHA host KV pool transfer dispatch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.device_pool_info import KVBufferLayout
from sglang.srt.mem_cache.pool_host.mha import (
    AsymmetricMHATokenToKVPoolHost,
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.platforms.interface import PlatformCapabilities
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_host(layout: str) -> AsymmetricMHATokenToKVPoolHost:
    host = AsymmetricMHATokenToKVPoolHost.__new__(AsymmetricMHATokenToKVPoolHost)
    host._transfer_device = torch.device("cpu")
    host.layout = layout
    host.page_size = 2
    host.layer_num = 3
    host.target_layer_num = 3
    host.head_num = 2
    host.head_dim = 4
    host.v_head_dim = 6
    host.dtype = torch.float16

    if layout == "page_first":
        k_dims = (8, host.layer_num, host.head_num, host.head_dim)
        v_dims = (8, host.layer_num, host.head_num, host.v_head_dim)
    elif layout == "page_first_direct":
        host.page_num = 4
        k_dims = (
            host.page_num,
            host.layer_num,
            host.page_size,
            host.head_num,
            host.head_dim,
        )
        v_dims = (
            host.page_num,
            host.layer_num,
            host.page_size,
            host.head_num,
            host.v_head_dim,
        )
    else:
        raise ValueError(f"Unsupported test layout: {layout}")

    host.kv_buffer = (torch.empty(k_dims), torch.empty(v_dims))
    host.can_use_write_back_jit = False
    return host


def _make_device_pool(host: AsymmetricMHATokenToKVPoolHost) -> SimpleNamespace:
    size = 8
    k_buffer = [
        torch.empty(size, host.head_num, host.head_dim) for _ in range(host.layer_num)
    ]
    v_buffer = [
        torch.empty(size, host.head_num, host.v_head_dim) for _ in range(host.layer_num)
    ]
    host.device_k_buffers = tuple(k_buffer)
    host.device_v_buffers = tuple(v_buffer)
    host.device_k_data_ptrs = torch.tensor(
        [x.data_ptr() for x in k_buffer], dtype=torch.uint64
    )
    host.device_v_data_ptrs = torch.tensor(
        [x.data_ptr() for x in v_buffer], dtype=torch.uint64
    )
    host.device_pool = SimpleNamespace(
        layer_num=host.layer_num,
        layer_shard_enabled=False,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        k_data_ptrs=host.device_k_data_ptrs,
        v_data_ptrs=host.device_v_data_ptrs,
    )
    return host.device_pool


class TestAsymmetricMHATokenToKVPoolHost(CustomTestCase):
    def test_origins_reject_host_paths_that_do_not_transfer_them(self):
        for pool_cls, layout in (
            (AsymmetricMHATokenToKVPoolHost, KVBufferLayout.NHD),
            (MHATokenToKVPoolHost, KVBufferLayout.HND),
        ):
            with self.subTest(pool=pool_cls.__name__, layout=layout):
                with self.assertRaisesRegex(ValueError, "origins require"):
                    pool_cls(
                        buffer_info=SimpleNamespace(
                            buffers=SimpleNamespace(layout=layout)
                        ),
                        host_to_device_ratio=2,
                        host_size=0,
                        page_size=2,
                        layout="page_first",
                        device_capacity_tokens=8,
                        start_layer=0,
                        end_layer=1,
                        token_origins=torch.zeros((10, 2), dtype=torch.int64),
                    )

    def test_factory_selects_asymmetric_pool_for_mismatched_kv_dims(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        def info(v_head_dim):
            return (
                MHATokenToKVPool(
                    size=8,
                    page_size=2,
                    dtype=torch.float16,
                    head_num=1,
                    head_dim=4,
                    v_head_dim=v_head_dim,
                    layer_num=1,
                    device="cpu",
                    enable_memory_saver=False,
                )
                .get_device_pool_infos()[0]
                .buffer_info
            )

        symmetric_pool = info(4)
        asymmetric_pool = info(6)

        self.assertIs(get_mha_host_pool_cls(symmetric_pool), MHATokenToKVPoolHost)
        self.assertIs(
            get_mha_host_pool_cls(asymmetric_pool), AsymmetricMHATokenToKVPoolHost
        )

    def test_builds_over_a_real_device_pool(self):
        # The asymmetric pool has per-side row widths and no `token_stride_size`,
        # so building it must not need one for its packed device rows.
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        device = MHATokenToKVPool(
            size=15,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            v_head_dim=6,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
        )
        host = AsymmetricMHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=2,
            layout="page_first",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device.size
            if device.host_capacity_tokens is None
            else device.host_capacity_tokens,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            write_back_staging=device.hicache_write_back_staging,
        )
        self.assertTrue(host.device_rows_packed)

    def test_staged_write_back_jit_uses_separate_kv_buffers(self):
        host = _make_host("page_first")
        host.page_num = 4
        host.v_head_dim = 8
        buffer_info = SimpleNamespace(
            device=torch.device("cuda"),
            head_num=host.head_num,
            head_dim=host.head_dim,
            v_head_dim=host.v_head_dim,
            dtype=host.dtype,
        )
        cpu_empty = torch.empty

        def _cpu_empty(shape, *, dtype, device):
            return cpu_empty(shape, dtype=dtype)

        with (
            mock.patch("sglang.srt.mem_cache.pool_host.mha._is_cuda", True),
            mock.patch("sglang.srt.mem_cache.pool_host.mha._is_hip", False),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.current_platform",
                SimpleNamespace(
                    capabilities=PlatformCapabilities(hicache_device_kernels=True)
                ),
            ),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.can_use_write_back_jit_kernel",
                return_value=True,
            ) as can_use,
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.torch.empty",
                side_effect=_cpu_empty,
            ),
        ):
            host._init_write_back_staging_buffers(buffer_info, None)

        self.assertTrue(host.can_use_write_back_jit)
        self.assertEqual(host.staging_page_capacity, 4)
        self.assertEqual(host.staging_token_capacity, 8)
        self.assertEqual(host.staging_k_buffer.shape, (8, 3, 2, 4))
        self.assertEqual(host.staging_v_buffer.shape, (8, 3, 2, 8))
        self.assertEqual(
            [call.kwargs["element_size"] for call in can_use.call_args_list], [16, 32]
        )

    def test_kernel_load_splits_k_and_v_with_separate_strides(self):
        # Dispatch-only test: the CUDA kernel is mocked; this verifies that K and
        # V are sent as separate single-buffer calls with their own byte strides.
        host = _make_host("page_first")
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with mock.patch(
            "sglang.srt.mem_cache.pool_host.mha.transfer_kv_per_layer_mla_pf_lf",
            create=True,
        ) as transfer:
            host.load_to_device_per_layer(
                device_pool,
                host_indices,
                device_indices,
                layer_id=1,
                io_backend="kernel",
            )

        self.assertEqual(transfer.call_count, 2)
        k_call, v_call = transfer.call_args_list
        self.assertIs(k_call.kwargs["src"], host.k_buffer)
        self.assertIs(k_call.kwargs["dst"], device_pool.k_buffer[1])
        self.assertEqual(k_call.kwargs["item_size"], 16)
        self.assertEqual(k_call.kwargs["src_layout_dim"], 48)
        self.assertIs(v_call.kwargs["src"], host.v_buffer)
        self.assertIs(v_call.kwargs["dst"], device_pool.v_buffer[1])
        self.assertEqual(v_call.kwargs["item_size"], 24)
        self.assertEqual(v_call.kwargs["src_layout_dim"], 72)

    def test_kernel_backup_splits_k_and_v_with_separate_strides(self):
        # Dispatch-only test: D2H backup must pass separate K/V layer pointer
        # tables so the single-buffer MLA kernel gets the correct stride per side.
        host = _make_host("page_first")
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with mock.patch(
            "sglang.srt.mem_cache.pool_host.mha.transfer_kv_all_layer_mla_lf_pf",
            create=True,
        ) as transfer:
            host.backup_from_device_all_layer(
                device_pool, host_indices, device_indices, io_backend="kernel"
            )

        self.assertEqual(transfer.call_count, 2)
        k_call, v_call = transfer.call_args_list
        self.assertIs(k_call.kwargs["src_layers"], device_pool.k_data_ptrs)
        self.assertIs(k_call.kwargs["dst"], host.k_buffer)
        self.assertEqual(k_call.kwargs["item_size"], 16)
        self.assertEqual(k_call.kwargs["dst_layout_dim"], 48)
        self.assertIs(v_call.kwargs["src_layers"], device_pool.v_data_ptrs)
        self.assertIs(v_call.kwargs["dst"], host.v_buffer)
        self.assertEqual(v_call.kwargs["item_size"], 24)
        self.assertEqual(v_call.kwargs["dst_layout_dim"], 72)

    def test_kernel_backup_uses_staged_kernel_for_each_kv_buffer(self):
        host = _make_host("page_first")
        host.can_use_write_back_jit = True
        host.staging_k_buffer = torch.empty(4, 3, 2, 4)
        host.staging_v_buffer = torch.empty(4, 3, 2, 6)
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with (
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.jit_transfer_hicache_all_layer_mla_staged_lf_pf"
            ) as staged,
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.transfer_kv_all_layer_mla_lf_pf",
                create=True,
            ) as fallback,
        ):
            host.backup_from_device_all_layer(
                device_pool, host_indices, device_indices, io_backend="kernel"
            )

        self.assertEqual(staged.call_count, 2)
        self.assertEqual(fallback.call_count, 0)
        k_call, v_call = staged.call_args_list
        self.assertIs(k_call.kwargs["ptr_src"], device_pool.k_data_ptrs)
        self.assertIs(k_call.kwargs["staging"], host.staging_k_buffer)
        self.assertIs(k_call.kwargs["dst"], host.k_buffer)
        self.assertIs(v_call.kwargs["ptr_src"], device_pool.v_data_ptrs)
        self.assertIs(v_call.kwargs["staging"], host.staging_v_buffer)
        self.assertIs(v_call.kwargs["dst"], host.v_buffer)

    def test_staged_kernel_backup_load_roundtrip_preserves_asymmetric_kv(self):
        """Staged write-back must preserve both K and V values across a round trip."""
        host = _make_host("page_first")
        host.can_use_write_back_jit = True
        host.staging_k_buffer = torch.empty(4, 3, 2, 4)
        host.staging_v_buffer = torch.empty(4, 3, 2, 6)
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        for layer_id in range(host.layer_num):
            device_pool.k_buffer[layer_id].copy_(
                torch.arange(device_pool.k_buffer[layer_id].numel()).reshape_as(
                    device_pool.k_buffer[layer_id]
                )
                + layer_id * 1000
            )
            device_pool.v_buffer[layer_id].copy_(
                torch.arange(device_pool.v_buffer[layer_id].numel()).reshape_as(
                    device_pool.v_buffer[layer_id]
                )
                + layer_id * 10000
            )

        expected_k = [buffer[device_indices].clone() for buffer in device_pool.k_buffer]
        expected_v = [buffer[device_indices].clone() for buffer in device_pool.v_buffer]
        buffers_by_ptrs = {
            tuple(device_pool.k_data_ptrs.tolist()): device_pool.k_buffer,
            tuple(device_pool.v_data_ptrs.tolist()): device_pool.v_buffer,
        }

        def staged_copy(*, ptr_src, src_indices, dst_indices, dst, **_):
            src_buffers = buffers_by_ptrs[tuple(ptr_src.tolist())]
            for layer_id, src in enumerate(src_buffers):
                dst[dst_indices, layer_id] = src[src_indices]

        def per_layer_copy(*, src, dst, src_indices, dst_indices, layer_id, **_):
            dst[dst_indices] = src[src_indices, layer_id]

        with (
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.jit_transfer_hicache_all_layer_mla_staged_lf_pf",
                side_effect=staged_copy,
            ),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.mha.transfer_kv_per_layer_mla_pf_lf",
                side_effect=per_layer_copy,
                create=True,
            ),
        ):
            host.backup_from_device_all_layer(
                device_pool, host_indices, device_indices, io_backend="kernel"
            )
            for buffer in device_pool.k_buffer + device_pool.v_buffer:
                buffer.zero_()
            for layer_id in range(host.layer_num):
                host.load_to_device_per_layer(
                    device_pool,
                    host_indices,
                    device_indices,
                    layer_id=layer_id,
                    io_backend="kernel",
                )

        for layer_id in range(host.layer_num):
            torch.testing.assert_close(
                host.k_buffer[host_indices, layer_id], expected_k[layer_id]
            )
            torch.testing.assert_close(
                host.v_buffer[host_indices, layer_id], expected_v[layer_id]
            )
            torch.testing.assert_close(
                device_pool.k_buffer[layer_id][device_indices], expected_k[layer_id]
            )
            torch.testing.assert_close(
                device_pool.v_buffer[layer_id][device_indices], expected_v[layer_id]
            )

    def test_direct_load_splits_k_and_v_for_page_first_direct(self):
        # Direct kernels derive copy size from each call's first tensor, so K/V
        # must be dispatched separately when their head dims differ.
        host = _make_host("page_first_direct")
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with mock.patch(
            "sglang.srt.mem_cache.pool_host.mha.transfer_kv_per_layer_direct_pf_lf",
            create=True,
        ) as transfer:
            host.load_to_device_per_layer(
                device_pool,
                host_indices,
                device_indices,
                layer_id=2,
                io_backend="direct",
            )

        self.assertEqual(transfer.call_count, 2)
        k_call, v_call = transfer.call_args_list
        self.assertEqual(len(k_call.kwargs["src_ptrs"]), 1)
        self.assertEqual(len(k_call.kwargs["dst_ptrs"]), 1)
        self.assertIs(k_call.kwargs["src_ptrs"][0], host.k_buffer)
        self.assertIs(k_call.kwargs["dst_ptrs"][0], device_pool.k_buffer[2])
        self.assertEqual(len(v_call.kwargs["src_ptrs"]), 1)
        self.assertEqual(len(v_call.kwargs["dst_ptrs"]), 1)
        self.assertIs(v_call.kwargs["src_ptrs"][0], host.v_buffer)
        self.assertIs(v_call.kwargs["dst_ptrs"][0], device_pool.v_buffer[2])

    def test_direct_backup_splits_k_and_v_for_page_first_direct(self):
        host = _make_host("page_first_direct")
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with mock.patch(
            "sglang.srt.mem_cache.pool_host.mha.transfer_kv_all_layer_direct_lf_pf",
            create=True,
        ) as transfer:
            host.backup_from_device_all_layer(
                device_pool, host_indices, device_indices, io_backend="direct"
            )

        self.assertEqual(transfer.call_count, 2)
        k_call, v_call = transfer.call_args_list
        self.assertEqual(len(k_call.kwargs["src_ptrs"]), host.layer_num)
        self.assertEqual(len(k_call.kwargs["dst_ptrs"]), 1)
        self.assertIs(k_call.kwargs["src_ptrs"][0], device_pool.k_buffer[0])
        self.assertIs(k_call.kwargs["dst_ptrs"][0], host.k_buffer)
        self.assertEqual(len(v_call.kwargs["src_ptrs"]), host.layer_num)
        self.assertEqual(len(v_call.kwargs["dst_ptrs"]), 1)
        self.assertIs(v_call.kwargs["src_ptrs"][0], device_pool.v_buffer[0])
        self.assertIs(v_call.kwargs["dst_ptrs"][0], host.v_buffer)

    def test_direct_requires_page_first_direct_layout(self):
        host = _make_host("page_first")
        device_pool = _make_device_pool(host)
        host_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7], dtype=torch.int64)

        with self.assertRaisesRegex(ValueError, "expected 'page_first_direct'"):
            host.load_to_device_per_layer(
                device_pool,
                host_indices,
                device_indices,
                layer_id=2,
                io_backend="direct",
            )


if __name__ == "__main__":
    unittest.main()
