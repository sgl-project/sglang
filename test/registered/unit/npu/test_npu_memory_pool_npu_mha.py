"""Unit tests for the NPU MHA KV memory pools."""

import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUMHATokenToKOnlyPool,
    NPUMHATokenToKVPool,
    NPUMiniMaxSparseKVPool,
    _init_npu_conv_state,
    _mla_fia_nz_scatter_indices,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


def _torch_npu_ns():
    return patch.object(
        torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True
    )


def _make_mha_pool(**overrides):
    kwargs: dict[str, Any] = dict(
        size=16,
        page_size=1,
        dtype=torch.float16,
        head_num=2,
        head_dim=4,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    kwargs.update(overrides)
    return NPUMHATokenToKVPool(**kwargs)


def _fia_views(pool):
    """Rebuild the per-layer FIA views the pools expose when use_fia is on."""
    pool.use_fia = True
    pool.k_buffer = [
        pool._hicache_k_buffer[i].view(-1, 1, pool.head_num, pool.head_dim)
        for i in range(pool.layer_num)
    ]
    pool.v_buffer = [
        pool._hicache_v_buffer[i].view(-1, 1, pool.head_num, pool.v_head_dim)
        for i in range(pool.layer_num)
    ]


def _layer(layer_id: int = 0, scheme: Any = None) -> RadixAttention:
    """A RadixAttention carrying only the attributes the pool code reads.

    Built with ``object.__new__`` so the device-bound ``__init__`` never runs.
    """
    layer = object.__new__(RadixAttention)
    setattr(layer, "layer_id", layer_id)
    if scheme is not None:
        setattr(layer, "scheme", scheme)
    return layer


class TestModuleHelpers(CustomTestCase):
    def test_scatter_indices_layout(self):
        loc = torch.tensor([0, 3])
        rows = _mla_fia_nz_scatter_indices(loc, head_dim=32, page_size=2)
        # 2 tokens x 2 tiles, one column per row.
        self.assertEqual(rows.shape, (4, 1))
        # First token, both tiles, slot 0 of page 0.
        self.assertTrue(torch.equal(rows[:2, 0], torch.tensor([0, 2])))
        # Second token lives on page 1, slot 1.
        self.assertTrue(torch.equal(rows[2:, 0], torch.tensor([5, 7])))

    def test_scatter_indices_rejects_unaligned_head_dim(self):
        with self.assertRaises(ValueError):
            _mla_fia_nz_scatter_indices(torch.tensor([0]), head_dim=24, page_size=1)

    def test_scatter_indices_rejects_nonpositive_page(self):
        with self.assertRaises(ValueError):
            _mla_fia_nz_scatter_indices(torch.tensor([0]), head_dim=16, page_size=0)

    def test_conv_state_grows_window_per_draft_token(self):
        source = torch.zeros(2, 3, 5, 7)
        # Mamba/GDN shapes arrive as (channels, window).
        out = _init_npu_conv_state(source, [(4, 3)], speculative_num_draft_tokens=3)
        # window 3 grows by draft - 1 = 2; channels stay last.
        self.assertEqual(out[0].shape, (2, 3, 5, 4))
        self.assertTrue(torch.equal(out[0], torch.zeros(2, 3, 5, 4)))

    def test_conv_state_kda_keeps_window_first(self):
        source = torch.zeros(2, 3, 5, 7)
        out = _init_npu_conv_state(source, [(5, 7)], is_kda=True)
        self.assertEqual(out[0].shape, (2, 3, 5, 7))


class TestNPUMHAInitAndInfos(CustomTestCase):
    def test_buffers_are_paged_and_contiguous(self):
        pool = _make_mha_pool()
        # One extra padded slot 0 page.
        self.assertIsInstance(pool.k_buffer, torch.Tensor)
        self.assertEqual(pool.k_buffer.shape, (2, 17, 1, 2, 4))
        self.assertIs(pool.k_buffer, pool._hicache_k_buffer)
        k, v = pool.get_hicache_transfer_buffers()
        self.assertIs(k, pool._hicache_k_buffer)
        self.assertIs(v, pool._hicache_v_buffer)
        pool._init_kv_copy_and_warmup()
        self.assertIsNone(pool._kv_copy_config)

    def test_contiguous_buf_infos_without_fia(self):
        pool = _make_mha_pool()
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        self.assertEqual(len(ptrs), 4)
        self.assertEqual(len(lens), 4)
        # Without FIA an item is one slot row.
        self.assertEqual(items[0], pool.k_buffer[0][0].nbytes)

    def test_contiguous_buf_infos_with_fia(self):
        pool = _make_mha_pool()
        _fia_views(pool)
        _, _, items = pool.get_contiguous_buf_infos()
        self.assertEqual(items[0], pool.k_buffer[0][0].nbytes * pool.page_size)

    def test_scale_buffer_infos(self):
        pool = _make_mha_pool()
        pool.k_scale_buffer = [torch.zeros(4, 2), torch.zeros(4, 2)]
        pool.v_scale_buffer = [torch.zeros(4, 2), torch.zeros(4, 2)]
        k, v = pool.get_kv_scale_buffer(layer_id=1)
        self.assertIs(k, pool.k_scale_buffer[1])
        ptrs, lens, items = pool.get_kv_scale_buf_infos()
        self.assertEqual(len(ptrs), 2)
        self.assertEqual(items[0], pool.k_scale_buffer[0][0].nbytes)

    def test_buffer_info_without_scales(self):
        pool = _make_mha_pool()
        info = pool._mha_buffer_info()
        self.assertEqual(info.page_size, pool.page_size)
        self.assertIsNone(info.scales)
        self.assertEqual(len(info.buffers.k), pool.layer_num)

    def test_buffer_info_with_modelslim_scales(self):
        pool = _make_mha_pool()
        pool.is_modelslim_mxfp8 = True
        pool.k_scale_buffer = [torch.zeros(1, 2)]
        pool.v_scale_buffer = [torch.zeros(1, 2)]
        pool._hicache_k_scale_buffer = torch.zeros(1, 2)
        info = pool._mha_buffer_info()
        self.assertIsNotNone(info.scales)
        self.assertIs(info.scales.k, pool._hicache_k_scale_buffer)


class TestNPUMHASetKvBuffer(CustomTestCase):
    def test_default_reshape_and_cache_path(self):
        pool = _make_mha_pool()
        with (
            patch.object(pool_mod, "reshape_and_cache", create=True) as reshape_mock,
            patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock,
        ):
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )
        kwargs = reshape_mock.call_args.kwargs
        self.assertEqual(kwargs["key_cache"].shape, (17, 1, 2, 4))
        self.assertEqual(kwargs["slot_indices"].dtype, torch.int32)
        scatter_mock.assert_not_called()

    def test_dtype_conversion_divides_by_scales(self):
        pool = _make_mha_pool()
        k = torch.full((2, 2, 4), 4.0)
        v = torch.full((2, 2, 4), 8.0)
        with patch.object(pool_mod, "reshape_and_cache", create=True):
            pool.set_kv_buffer(
                _layer(), torch.tensor([0, 1]), k, v, k_scale=2.0, v_scale=4.0
            )
        self.assertTrue(torch.equal(k, torch.full_like(k, 2.0)))
        self.assertTrue(torch.equal(v, torch.full_like(v, 2.0)))

    def test_store_dtype_view(self):
        pool = _make_mha_pool()
        pool.store_dtype = torch.int32
        with patch.object(pool_mod, "reshape_and_cache", create=True) as reshape_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, 2, 4),
                torch.zeros(1, 2, 4),
            )
        key = reshape_mock.call_args.kwargs["key"]
        self.assertEqual(key.dtype, torch.int32)

    def test_fia_scatter_path(self):
        pool = _make_mha_pool()
        _fia_views(pool)
        with (
            patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock,
            patch.object(pool_mod, "reshape_and_cache", create=True) as reshape_mock,
        ):
            pool.set_kv_buffer(
                _layer(1),
                torch.tensor([0, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )
        # One scatter for K, one for V.
        self.assertEqual(scatter_mock.call_count, 2)
        reshape_mock.assert_not_called()

    def test_scatter_pa_kv_cache_path(self):
        pool = _make_mha_pool()
        _fia_views(pool)
        pool.use_scatter_pa_kv_cache = True
        with (
            patch.object(
                pool_mod,
                "torch_npu",
                SimpleNamespace(npu_scatter_pa_kv_cache=MagicMock()),
                create=True,
            ),
            patch.object(
                pool_mod, "scatter_pa_kv_cache", create=True
            ) as scatter_pa_mock,
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_op_supported",
                return_value=True,
            ),
        ):
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )
        kwargs = scatter_pa_mock.call_args.kwargs
        self.assertEqual(kwargs["cache_mode"], "Norm")

    def test_modelslim_quantizes_and_writes_scale(self):
        pool = _make_mha_pool(head_dim=64, size=16)
        _fia_views(pool)
        pool.is_modelslim_mxfp8 = True
        pool.k_scale_buffer = [torch.zeros(17, 1, 2, 2)]
        layer = _layer(
            scheme=SimpleNamespace(
                quantize_cache=lambda k, v: (k, v, torch.zeros(2, 2, 2))
            )
        )
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                layer,
                torch.tensor([0, 1]),
                torch.zeros(2, 2, 64),
                torch.zeros(2, 2, 64),
            )
        # K, V, and the K scale all scatter into their buffers.
        self.assertEqual(scatter_mock.call_count, 3)

    def test_row_mismatch_raises(self):
        pool = _make_mha_pool()
        _fia_views(pool)
        with self.assertRaises(ValueError):
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0, 1]),
                torch.zeros(3, 2, 4),
                torch.zeros(2, 2, 4),
            )


class TestNPUMHASetPrefixValid(CustomTestCase):
    def test_falls_back_to_parent_when_disabled(self):
        pool = _make_mha_pool()
        pool.use_triton_prefix_kv_cache_store = False
        with patch.object(MHATokenToKVPool, "set_kv_buffer_prefix_valid") as parent:
            pool.set_kv_buffer_prefix_valid(
                _layer(),
                torch.zeros(2, 1, dtype=torch.long),
                torch.tensor([1, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )
        parent.assert_called_once()

    def test_triton_store_launches_kernel(self):
        pool = _make_mha_pool()
        pool.use_triton_prefix_kv_cache_store = True
        kernel = MagicMock()
        module = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
        setattr(module, "store_kv_cache_prefix_valid", kernel)
        with patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
                "sgl_kernel_npu.operators": types.ModuleType(
                    "sgl_kernel_npu.operators"
                ),
                "sgl_kernel_npu.operators.mem_cache": module,
            },
        ):
            pool.set_kv_buffer_prefix_valid(
                _layer(),
                torch.zeros(2, 1, dtype=torch.long),
                torch.tensor([1, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )
        kernel.assert_called_once()
        self.assertEqual(pool._debug_prefix_valid_backend, "npu_triton")

    def test_rejects_non_2d_locs(self):
        pool = _make_mha_pool()
        pool.use_triton_prefix_kv_cache_store = True
        with self.assertRaises(ValueError):
            pool.set_kv_buffer_prefix_valid(
                _layer(),
                torch.zeros(2),
                torch.tensor([1, 1]),
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 4),
            )

    def test_rejects_row_mismatch(self):
        pool = _make_mha_pool()
        pool.use_triton_prefix_kv_cache_store = True
        with self.assertRaises(ValueError):
            pool.set_kv_buffer_prefix_valid(
                _layer(),
                torch.zeros(2, 1, dtype=torch.long),
                torch.tensor([1, 1]),
                torch.zeros(3, 2, 4),
                torch.zeros(2, 2, 4),
            )


class TestNPUMHACpuCopy(CustomTestCase):
    def test_chunked_copy_splits_and_skips_none(self):
        pool = _make_mha_pool()
        pool.cpu_offloading_chunk_size = 1
        k = torch.arange(4).view(4, 1)
        v = torch.arange(4).view(4, 1) + 10
        out = pool._chunk_copy_npu_to_cpu([[k, v], [None, v]], torch.tensor([0, 2]))
        # One chunk per selected row because chunk_size == 1.
        self.assertEqual(len(out[0]), 2)
        self.assertEqual(len(out[0][0]), 2)
        # None entries are dropped.
        self.assertEqual(len(out[1][0]), 1)

    def test_roundtrip_get_and_load(self):
        pool = _make_mha_pool()
        pool.cpu_offloading_chunk_size = 2
        pool.k_buffer[0].fill_(3.0)
        pool.v_buffer[0].fill_(5.0)
        indices = torch.tensor([0, 1, 3])
        with _torch_npu_ns():
            snapshot = pool.get_cpu_copy(indices)
            pool.k_buffer[0].zero_()
            pool.v_buffer[0].zero_()
            pool.load_cpu_copy(snapshot, indices)
        self.assertTrue(torch.all(pool.k_buffer[0][indices] == 3.0))
        self.assertTrue(torch.all(pool.v_buffer[0][indices] == 5.0))
        # Untouched rows stay zero.
        self.assertTrue(torch.all(pool.k_buffer[0][2] == 0))


class TestNPUMHAKOnlyPool(CustomTestCase):
    def _make(self, **overrides):
        kwargs: dict[str, Any] = dict(
            size=16,
            page_size=1,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        kwargs.update(overrides)
        return NPUMHATokenToKOnlyPool(**kwargs)

    def test_key_buffer_returns_pool_rows(self):
        pool = self._make()
        self.assertEqual(
            pool._get_key_buffer(0).data_ptr(), pool.k_buffer[0].data_ptr()
        )
        pool.store_dtype = torch.int32
        # The view casts storage back to the pool's logical dtype.
        self.assertEqual(pool._get_key_buffer(0).dtype, pool.dtype)

    def test_set_k_buffer_scatters(self):
        pool = self._make()
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_k_buffer(1, torch.tensor([0, 1]), torch.zeros(2, 2, 4))
        args = scatter_mock.call_args.args
        self.assertEqual(args[0].shape, (17, 2, 4))
        self.assertEqual(args[1].shape, (2, 1))

    def test_contiguous_infos_both_layouts(self):
        pool = self._make()
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        self.assertEqual(len(ptrs), 2)
        self.assertEqual(items[0], pool.k_buffer[0][0].nbytes)
        pool.use_fia = True
        pool.k_buffer = [
            pool.k_buffer_tensor[i].view(-1, 1, 2, 4) for i in range(pool.layer_num)
        ]
        _, _, items = pool.get_contiguous_buf_infos()
        self.assertEqual(items[0], pool.k_buffer[0][0].nbytes * pool.page_size)

    def test_size_bytes_counts_only_keys(self):
        pool = self._make()
        key_bytes, value_bytes = pool.get_kv_size_bytes()
        self.assertGreater(key_bytes, 0)
        self.assertEqual(value_bytes, 0)


class TestNPUMiniMaxSparsePool(CustomTestCase):
    def _make(self, disable_value_sparse):
        return NPUMiniMaxSparseKVPool(
            size=16,
            page_size=1,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            idx_head_dim=4,
            dense_layer_ids=[0],
            sparse_layer_ids=[1],
            device="cpu",
            disable_value_sparse_layer_ids=disable_value_sparse,
            start_layer=0,
            end_layer=2,
        )

    def test_index_k_pool_uses_npu_konly_pool(self):
        pool = self._make([1])
        self.assertIsInstance(pool.index_k_pool, NPUMHATokenToKOnlyPool)
        ptrs, lens, items = pool.get_index_k_state_buf_infos()
        self.assertEqual(len(ptrs), pool.index_k_pool.layer_num)
        self.assertEqual(items[0], pool.index_k_pool.get_key_buffer(0)[0].nbytes)

    def test_index_k_pool_fia_item_len_scales_by_page(self):
        pool = self._make([1])
        inner = pool.index_k_pool
        self.assertIsInstance(inner, NPUMHATokenToKOnlyPool)
        inner.use_fia = True
        inner.k_buffer = [
            inner.k_buffer_tensor[i].view(-1, 1, inner.head_num, inner.head_dim)
            for i in range(inner.layer_num)
        ]
        _, _, items = pool.get_index_k_state_buf_infos()
        self.assertEqual(items[0], inner.get_key_buffer(0)[0].nbytes * inner.page_size)


if __name__ == "__main__":
    unittest.main()
