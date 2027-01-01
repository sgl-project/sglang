"""Unit tests for NPU KV and MLA memory pools in sglang.srt.hardware_backend.npu.memory_pool_npu."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPool,
    NPUMHATokenToKOnlyPool,
    NPUMHATokenToKVPool,
    NPUMiniMaxSparseKVPool,
    NPUMLATokenToKVPool,
    _init_npu_conv_state,
    _mla_fia_nz_scatter_indices,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_INT8,
)
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=15, suite="extra-a-test-npu")


def _init_cache(self, **kwargs):
    self.__dict__.update(kwargs)
    self.start_layer = kwargs["start_layer"] or 0
    self.store_dtype = self.dtype
    self.layer_transfer_counter = None
    self.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())


def _make_mha(env=None, **overrides):
    kwargs: dict[str, Any] = dict(
        size=16,
        page_size=128,
        dtype=torch.float16,
        head_num=2,
        head_dim=4,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    kwargs.update(overrides)
    env = env or {}
    with patch.object(
        pool_mod, "get_bool_env_var", side_effect=lambda name, *a: env.get(name, False)
    ):
        return NPUMHATokenToKVPool(**kwargs)


def _make_konly(env=None, **overrides):
    kwargs: dict[str, Any] = dict(
        size=16,
        page_size=128,
        dtype=torch.float16,
        head_num=2,
        head_dim=4,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    kwargs.update(overrides)
    env = env or {}
    with patch.object(
        pool_mod, "get_bool_env_var", side_effect=lambda name, *a: env.get(name, False)
    ):
        return NPUMHATokenToKOnlyPool(**kwargs)


def _branches_make_mla(
    env=None,
    parallel=None,
    sparse_offload=False,
    **overrides,
):
    args: dict[str, Any] = dict(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        kv_lora_rank=64,
        qk_rope_head_dim=8,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        index_head_dim=32,
        index_size=256,
    )
    args.update(overrides)
    env = env or {}
    parallel = parallel or SimpleNamespace(attn_dcp_size=1, attn_dcp_rank=0)
    with (
        patch.object(KVCache, "__init__", _init_cache),
        patch.object(NPUMLATokenToKVPool, "_finalize_allocation_log", MagicMock()),
        patch.object(
            pool_mod,
            "get_bool_env_var",
            side_effect=lambda name, *a: env.get(name, False),
        ),
        patch.object(pool_mod, "get_parallel", return_value=parallel),
        patch.object(
            pool_mod.envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD,
            "get",
            return_value=sparse_offload,
        ),
    ):
        return NPUMLATokenToKVPool(**args)


def _detach(obj):
    """Deep-copy a CPU snapshot (``tensor.to("cpu")`` is a no-op on CPU)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, list):
        return [_detach(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _detach(value) for key, value in obj.items()}
    return obj


def _layer(layer_id: int = 0, scheme: Any = None) -> RadixAttention:
    """A RadixAttention carrying only the attributes the pool code reads.

    Built with ``object.__new__`` so the device-bound ``__init__`` never runs.
    """
    layer = object.__new__(RadixAttention)
    setattr(layer, "layer_id", layer_id)
    if scheme is not None:
        setattr(layer, "scheme", scheme)
    return layer


class TestMhaInitVariants(CustomTestCase):
    def test_use_fia_builds_per_layer_views(self):
        pool = _make_mha(env={"ASCEND_USE_FIA": True}, size=256)
        self.assertTrue(pool.use_fia)
        self.assertIsInstance(pool.k_buffer, list)
        # (size // page_size + 1) * page_size rows, flattened per layer.
        self.assertEqual(pool.k_buffer[0].shape, (384, 1, 2, 4))

    def test_modelslim_mxfp8_allocates_scales(self):
        layout = SimpleNamespace(
            layout="gqa_mxfp8",
            local_kv_heads=2,
            key_head_dim=64,
            value_head_dim=64,
        )
        pool = _make_mha(modelslim_cache_layout=layout)
        self.assertTrue(pool.is_modelslim_mxfp8)
        self.assertEqual(pool.head_dim, 64)
        self.assertEqual(pool._hicache_k_scale_buffer.shape[-1], 2)
        self.assertEqual(len(pool.v_scale_buffer), pool.layer_num)
        self.assertIsNotNone(pool.host_capacity_bytes)
        self.assertGreater(pool.host_capacity_bytes, 0)

    def test_layer_id_override_uses_given_layer(self):
        pool = _make_mha()
        with patch.object(pool_mod, "reshape_and_cache", create=True) as reshape_mock:
            pool.set_kv_buffer(
                _layer(0),
                torch.tensor([0]),
                torch.zeros(1, 2, 4),
                torch.zeros(1, 2, 4),
                layer_id_override=1,
            )
        key_cache = reshape_mock.call_args.kwargs["key_cache"]
        self.assertEqual(
            key_cache.data_ptr(),
            pool.k_buffer[1].view(-1, pool.page_size, 2, 4).data_ptr(),
        )

    @patch.object(pool_mod, "store_kv_cache_prefix_valid")
    def test_store_dtype_prefix_valid_conversion(self, kernel):
        pool = _make_mha(dtype=torch.float8_e4m3fn)
        k = torch.ones(2, 2, 4)
        v = torch.full_like(k, 8)
        pool.set_kv_buffer_prefix_valid(
            _layer(), torch.tensor([[1, 2]]), torch.tensor([1]), k, v, 2.0, 4.0
        )
        stored_k, stored_v = kernel.call_args.args[2:4]
        self.assertTrue(torch.equal(stored_k, (k / 2).to(pool.dtype).view(torch.uint8)))
        self.assertTrue(torch.equal(stored_v, (v / 4).to(pool.dtype).view(torch.uint8)))
        self.assertTrue(torch.all(k == 1))
        self.assertTrue(torch.all(v == 8))


class TestKOnlyVariants(CustomTestCase):
    def test_use_fia_views(self):
        pool = _make_konly(env={"ASCEND_USE_FIA": True}, size=256)
        self.assertIsInstance(pool.k_buffer, list)
        self.assertEqual(pool.k_buffer[0].shape, (384, 1, 2, 4))

    def test_set_k_buffer_converts_dtypes(self):
        pool = _make_konly()
        pool.store_dtype = torch.int32
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_k_buffer(
                0, torch.tensor([0, 1]), torch.zeros(2, 2, 4, dtype=torch.float32)
            )
        value = scatter_mock.call_args.args[2]
        self.assertEqual(value.dtype, torch.int32)


class TestMlaInitVariants(CustomTestCase):
    def test_sparse_offload_requires_index_cache(self):
        with self.assertRaises(ValueError):
            _branches_make_mla(index_head_dim=None, sparse_offload=True)

    def test_int8_dtype_auto_selects_int8_indexer(self):
        # C8 INT8 storage packs 128-wide latent blocks + 4B scale + 16B rope = 148.
        pool = _branches_make_mla(
            dtype=torch.int8,
            indexer_quant_mode=None,
            kv_lora_rank=128,
            qk_rope_head_dim=8,
            kv_cache_dim=148,
            index_head_dim=128,
        )
        self.assertTrue(pool.dsa_kv_cache_store_c8)
        self.assertTrue(pool.indexer_kv_store_int8)
        self.assertEqual(pool.index_k_store_dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_dtype, torch.float16)
        self.assertIsNotNone(pool.index_k_scale_buffer)

    def test_int8_indexer_selects_int8_storage(self):
        # INT8 index storage requires the 128-wide Hadamard rotation.
        pool = _branches_make_mla(
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8, index_head_dim=128
        )
        self.assertTrue(pool.indexer_kv_store_int8)
        self.assertEqual(pool.index_k_store_dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_dtype, torch.float16)
        self.assertIsNotNone(pool.index_k_scale_buffer)

    def test_modelslim_layout_sets_storage_dtypes(self):
        layout = SimpleNamespace(key_dtype=torch.float16, value_dtype=torch.bfloat16)
        pool = _branches_make_mla(modelslim_cache_layout=layout)
        self.assertEqual(pool.store_dtype, torch.float16)
        self.assertEqual(pool.rope_dtype, torch.bfloat16)

    def test_kpool_compress_allocates_tail_buffers(self):
        pool = _branches_make_mla(
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=4,
            tail_extra_slots=1,
            skip_topk_layers=[False, True],
        )
        self.assertTrue(pool.kpool_use_compress)
        k, score = pool.get_compress_tail_buffers(0)
        self.assertEqual(k.shape, (5, 5, 32))
        # Skipped layers get a zero-row placeholder.
        k_skip, _ = pool.get_compress_tail_buffers(1)
        self.assertEqual(k_skip.shape[0], 0)
        self.assertGreater(pool.get_kv_size_bytes(), 0)

    def test_dcp_padding_applies(self):
        pool = _branches_make_mla(
            parallel=SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=0),
            is_draft_worker=True,
        )
        self.assertEqual(pool.kv_page_padding, 2)
        self.assertEqual(pool.index_page_padding, 2)


class TestMlaBranchPaths(CustomTestCase):
    def setUp(self):
        self.pool = _branches_make_mla()

    def test_mla_kv_buffer_layer_override(self):
        knope, _ = self.pool.get_mla_kv_buffer(
            _layer(0), torch.tensor([0]), layer_id_override=1
        )
        self.assertEqual(knope.shape[0], 1)

    def test_state_buf_infos_include_scales(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        ptrs, lens, items = self.pool.get_state_buf_infos()
        self.assertEqual(len(ptrs), 2 * self.pool.num_indexer_layers)

    def test_disagg_entries_combined(self):
        pool = _branches_make_mla(use_combined_kv_buffer=True)
        entries = pool._get_disagg_buffer_entries()
        self.assertEqual(len(entries), pool.layer_num)

    def test_disagg_entries_fp8_skips_value_half(self):
        self.pool.dsa_kv_cache_store_c8 = True
        entries = self.pool._get_disagg_buffer_entries()
        # Only packed attention KV; indexer buffers are separate state.
        self.assertEqual(len(entries), self.pool.layer_num)

    def test_disagg_entries_exclude_index_scales(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        entries = self.pool._get_disagg_buffer_entries()
        self.assertEqual(len(entries), 2 * self.pool.layer_num)

    def test_set_index_k_buffer_converts_dtype(self):
        # Same element size keeps the final reshape valid after the view.
        self.pool.store_dtype = torch.int16
        self.pool.index_k_store_dtype = torch.int16
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            self.pool.set_index_k_buffer(0, torch.tensor([0]), torch.zeros(1, 32))
        value = scatter_mock.call_args.args[2]
        self.assertEqual(value.dtype, torch.int16)

    def test_cpu_offload_buffers_include_scale_and_fp8(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        self.pool.dsa_kv_cache_store_c8 = True
        self.assertIsNotNone(self.pool.k_buffer)
        self.pool.k_buffer = self.pool.k_buffer.to(torch.uint8).view(
            torch.float8_e4m3fn
        )
        buffers = self.pool._get_cpu_offload_layer_buffers(0)
        self.assertEqual(len(buffers), 4)
        self.assertEqual(buffers[0].dtype, torch.uint8)

    def test_index_cache_buffers_fp8_view(self):
        self.pool.dsa_kv_cache_store_c8 = True
        self.pool.index_k_buffer = torch.zeros(
            2, 3, 128, 1, 32, dtype=torch.float8_e4m3fn
        )
        buffers = self.pool._get_index_cache_layer_buffers(0)
        self.assertEqual(buffers[0].dtype, torch.uint8)

    def test_load_index_cache_skips_layers_without_slot(self):
        self.pool.cpu_offloading_chunk_size = 2
        self.pool.indexer_layer_id_to_slot = {0: 0}
        self.assertIsNotNone(self.pool.index_k_buffer)
        flat_index = self.pool.index_k_buffer[0].flatten(0, 1)
        flat_index.fill_(9.0)
        indices = torch.tensor([0])
        snapshot = _detach(self.pool._get_index_cache_cpu_copy(indices))
        self.assertEqual(snapshot[1], [])
        flat_index.zero_()
        # Layer 1 has no indexer slot, so the load loop skips it while restoring layer 0.
        self.pool._load_index_cache_cpu_copy(snapshot, indices)
        self.assertTrue(torch.all(flat_index[indices] == 9.0))

    def test_load_cpu_copy_without_compress(self):
        self.pool.cpu_offloading_chunk_size = 2
        indices = torch.tensor([0])
        self.assertIsNotNone(self.pool.k_buffer)
        flat_k = self.pool.k_buffer[0].flatten(0, 1)
        flat_k.fill_(1.0)
        with patch.object(
            torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True
        ):
            snapshot = {
                "kv": _detach(self.pool._get_kv_cache_cpu_copy(indices)),
                "index": _detach(self.pool._get_index_cache_cpu_copy(indices)),
            }
            flat_k.zero_()
            self.pool.load_cpu_copy(snapshot, indices)
        self.assertTrue(torch.all(flat_k[indices] == 1.0))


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
    def test_fallback_writes_only_accepted_rows(self):
        def scatter(dst, indices, rows):
            dst.index_copy_(0, indices.flatten(), rows)

        def quantize(k, v):
            return k, v, torch.full_like(k[..., ::32], 42, dtype=torch.uint8)

        mxfp8 = SimpleNamespace(
            layout="gqa_mxfp8", local_kv_heads=2, key_head_dim=64, value_head_dim=64
        )
        for layout, kernel in ((mxfp8, MagicMock()), (None, None)):
            with (
                self.subTest(layout=layout),
                patch.object(pool_mod, "store_kv_cache_prefix_valid", kernel),
                patch.object(pool_mod, "scatter_nd_update_", scatter, create=True),
            ):
                pool = _make_mha(
                    env={"ASCEND_USE_FIA": True}, modelslim_cache_layout=layout
                )
                pool.use_scatter_pa_kv_cache = False
                k = torch.arange(4 * pool.head_dim, dtype=pool.dtype).view(2, 2, -1)
                v = k + 1
                pool.set_kv_buffer_prefix_valid(
                    _layer(scheme=SimpleNamespace(quantize_cache=quantize)),
                    torch.tensor([[3, 5]]),
                    torch.tensor([1]),
                    k,
                    v,
                    layer_id_override=1,
                )
                for cache, src in ((pool.k_buffer, k), (pool.v_buffer, v)):
                    torch.testing.assert_close(cache[1][3, 0], src[0])
                    self.assertEqual(cache[1][5].count_nonzero(), 0)
                if layout is mxfp8:
                    scales = pool.k_scale_buffer[1][0]
                    self.assertTrue((scales[3] == 42).all())
                    self.assertTrue((scales[5] == 127).all())

    @patch.object(pool_mod, "store_kv_cache_prefix_valid")
    def test_triton_store_preserves_strided_rows(self, kernel):
        for dtype, fia in ((torch.bfloat16, False), (torch.float16, True)):
            with self.subTest(dtype=dtype, fia=fia):
                pool = _make_mha(env={"ASCEND_USE_FIA": fia}, dtype=dtype, v_head_dim=3)
                k = torch.zeros(4, 2, 4, dtype=dtype)[::2]
                v = torch.zeros(4, 2, 3, dtype=dtype)[::2]
                kernel.reset_mock()
                pool.set_kv_buffer_prefix_valid(
                    _layer(), torch.tensor([[1, 2]]), torch.tensor([1]), k, v
                )
                kernel.assert_called_once()
                for actual, src in zip(kernel.call_args.args[2:4], (k, v)):
                    self.assertEqual(actual.data_ptr(), src.data_ptr())
                    self.assertEqual(actual.stride(), src.stride())

    @patch.object(pool_mod, "store_kv_cache_prefix_valid")
    def test_triton_store_packs_strided_heads(self, kernel):
        pool = _make_mha(dtype=torch.bfloat16, v_head_dim=3)
        k = torch.arange(16, dtype=pool.dtype).view(2, 4, 2).transpose(1, 2)
        v = torch.arange(12, dtype=pool.dtype).view(2, 3, 2).transpose(1, 2)
        pool.set_kv_buffer_prefix_valid(
            _layer(), torch.tensor([[1, 2]]), torch.tensor([1]), k, v
        )
        for actual, src in zip(kernel.call_args.args[2:4], (k, v)):
            self.assertTrue(actual.is_contiguous())
            torch.testing.assert_close(actual, src)

    def test_rejects_non_2d_locs(self):
        pool = _make_mha_pool()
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

    def test_move_k_cache_moves_page_major_token_rows(self):
        pool = self._make(size=8, page_size=2)
        pool.k_buffer_tensor.copy_(
            torch.arange(
                pool.k_buffer_tensor.numel(), dtype=pool.k_buffer_tensor.dtype
            ).view_as(pool.k_buffer_tensor)
        )
        tgt = torch.tensor([0, 3, 6])
        src = torch.tensor([2, 4, 1])
        expected = pool.k_buffer_tensor.clone()
        rows = expected.flatten(1, 2)
        rows.index_copy_(1, tgt, rows.index_select(1, src))

        pool.move_k_cache(tgt, src)
        torch.testing.assert_close(pool.k_buffer_tensor, expected)

        # FIA exposes per-layer views over the same contiguous storage.
        pool.use_fia = True
        pool.k_buffer = [
            pool.k_buffer_tensor[i].view(-1, 1, pool.head_num, pool.head_dim)
            for i in range(pool.layer_num)
        ]
        tgt2, src2 = torch.tensor([1, 4]), torch.tensor([0, 2])
        expected2 = pool.k_buffer_tensor.clone()
        rows = expected2.flatten(1, 2)
        rows.index_copy_(1, tgt2, rows.index_select(1, src2))

        pool.move_k_cache(tgt2, src2)
        torch.testing.assert_close(pool.k_buffer_tensor, expected2)
        torch.testing.assert_close(
            pool.k_buffer[0],
            pool.k_buffer_tensor[0].view(-1, 1, pool.head_num, pool.head_dim),
        )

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


class TestUnlimitedOCRV2KVPoolMove(CustomTestCase):
    def test_page_major_pools_own_token_move(self):
        from sglang.srt.mem_cache.memory_pool import UnlimitedOCRV2KVPool

        pool = UnlimitedOCRV2KVPool(
            size=8,
            page_size=2,
            dtype=torch.float32,
            head_num=2,
            head_dim=4,
            idx_head_dim=4,
            dense_layer_ids=[],
            sparse_layer_ids=[0],
            disable_value_sparse_layer_ids=[0],
            device="cpu",
            start_layer=0,
            end_layer=1,
            main_pool_cls=NPUMHATokenToKVPool,
            index_k_pool_cls=NPUMHATokenToKOnlyPool,
        )
        main = pool.main_pool
        index_k = pool.index_k_pool
        main._hicache_k_buffer.copy_(
            torch.arange(main._hicache_k_buffer.numel(), dtype=torch.float32).view_as(
                main._hicache_k_buffer
            )
        )
        main._hicache_v_buffer.copy_(
            torch.arange(main._hicache_v_buffer.numel(), dtype=torch.float32).view_as(
                main._hicache_v_buffer
            )
            + 1000
        )
        index_k.k_buffer_tensor.copy_(
            torch.arange(index_k.k_buffer_tensor.numel(), dtype=torch.float32).view_as(
                index_k.k_buffer_tensor
            )
        )
        tgt = torch.tensor([0, 3, 6])
        src = torch.tensor([2, 4, 1])
        expected_k = main._hicache_k_buffer.clone()
        rows = expected_k.flatten(1, 2)
        rows.index_copy_(1, tgt, rows.index_select(1, src))
        expected_v = main._hicache_v_buffer.clone()
        rows = expected_v.flatten(1, 2)
        rows.index_copy_(1, tgt, rows.index_select(1, src))
        expected_index_k = index_k.k_buffer_tensor.clone()
        rows = expected_index_k.flatten(1, 2)
        rows.index_copy_(1, tgt, rows.index_select(1, src))

        pool.move_kv_cache(tgt, src)

        torch.testing.assert_close(main._hicache_k_buffer, expected_k)
        torch.testing.assert_close(main._hicache_v_buffer, expected_v)
        torch.testing.assert_close(index_k.k_buffer_tensor, expected_index_k)


def _factory(cls):
    def make(**overrides):
        args: dict[str, Any] = dict(
            size=256,
            page_size=128,
            dtype=torch.bfloat16,
            kv_lora_rank=64,
            qk_rope_head_dim=8,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        args.update(overrides)
        with (
            patch.object(KVCache, "__init__", _init_cache),
            patch.object(cls, "_finalize_allocation_log", MagicMock()),
            patch.object(pool_mod, "get_bool_env_var", return_value=False),
            patch.object(
                pool_mod,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=1, attn_dcp_rank=0),
            ),
            patch.object(
                pool_mod.envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD,
                "get",
                return_value=False,
            ),
        ):
            return cls(**args)

    return make


def _mla_make_mla(**overrides):
    return _factory(NPUMLATokenToKVPool)(**overrides)


def _make_dsa(**overrides):
    return _factory(NPUDSATokenToKVPool)(**overrides)


class TestMLAConstruction(CustomTestCase):
    def test_buffers_and_layer_ids(self):
        pool = _mla_make_mla()
        self.assertIsNotNone(pool.k_buffer)
        self.assertEqual(pool.k_buffer.shape[0], 2)
        self.assertIsNone(pool.index_k_buffer)
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1])
        self.assertEqual(pool.get_state_layer_ids(), [])

    def test_index_buffers_and_layer_ids(self):
        pool = _mla_make_mla(index_head_dim=32, index_size=256)
        self.assertIsNotNone(pool.index_k_buffer)
        self.assertEqual(pool.index_k_buffer.shape[0], 2)
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1])
        self.assertEqual(pool.get_state_layer_ids(), [0, 1])

    def test_rejects_fp4_indexer(self):
        with self.assertRaises(ValueError):
            _mla_make_mla(use_fp4_indexer=True)

    def test_rejects_kpool_without_compress(self):
        with self.assertRaises(AssertionError):
            _mla_make_mla(index_kpool=4, index_kpool_compress=False)

    def test_dsa_pool_rejects_index_kpool_gt_one(self):
        with self.assertRaises(AssertionError):
            _make_dsa(index_head_dim=32, index_kpool=2)

    def test_dsa_pool_compacts_indexer_layers(self):
        pool = _make_dsa(
            index_head_dim=32,
            kv_lora_rank=64,
            qk_rope_head_dim=8,
            skip_topk_layers=[False, True],
        )
        self.assertEqual(pool.indexer_layer_ids, (0,))
        self.assertEqual(pool.num_indexer_layers, 1)
        self.assertFalse(pool.fp8_cast_on_write)

    def test_dsa_pool_defaults_to_all_layers(self):
        pool = _make_dsa(index_head_dim=32)
        self.assertEqual(pool.indexer_layer_ids, (0, 1))


class TestMLABuffers(CustomTestCase):
    def setUp(self):
        self.pool = _mla_make_mla(index_head_dim=32, index_size=256)

    def test_physical_page_size(self):
        self.pool.index_kpool = 4
        self.assertEqual(self.pool.physical_page_size, self.pool.page_size // 4)

    def test_key_and_value_buffers(self):
        key = self.pool.get_key_buffer(1)
        value = self.pool.get_value_buffer(1)
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        self.assertEqual(key.data_ptr(), self.pool.k_buffer[1].data_ptr())
        self.assertEqual(value.data_ptr(), self.pool.v_buffer[1].data_ptr())
        self.pool.store_dtype = torch.int32
        self.assertEqual(self.pool.get_key_buffer(0).dtype, self.pool.dtype)

    def test_index_k_buffer(self):
        self.assertIsNotNone(self.pool.index_k_buffer)
        self.assertEqual(
            self.pool.get_index_k_buffer(1).data_ptr(),
            self.pool.index_k_buffer[1].data_ptr(),
        )
        self.assertEqual(
            self.pool.get_index_k_with_scale_buffer(0).data_ptr(),
            self.pool.index_k_buffer[0].data_ptr(),
        )
        self.pool.store_dtype = torch.int32
        self.assertEqual(self.pool.get_index_k_buffer(0).dtype, self.pool.dtype)

    def test_index_k_buffer_requires_allocation(self):
        pool = _mla_make_mla()
        with self.assertRaises(RuntimeError):
            pool.get_index_k_buffer(0)

    def test_indexer_slot(self):
        self.assertEqual(self.pool._get_indexer_slot(1), 1)
        self.assertEqual(self.pool._kv_local_offset(1), 1)

    def test_disabled_native_cache_raises(self):
        self.pool.k_buffer = None
        with self.assertRaises(RuntimeError):
            self.pool.get_key_buffer(0)
        with self.assertRaises(RuntimeError):
            self.pool.get_contiguous_buf_infos()

    def test_kv_buffer_without_compress(self):
        k, v = self.pool.get_kv_buffer(0)
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        self.assertEqual(k.data_ptr(), self.pool.k_buffer[0].data_ptr())
        self.assertEqual(v.data_ptr(), self.pool.v_buffer[0].data_ptr())

    def test_kv_buffer_with_kpool_compress(self):
        self.pool.index_kpool = 4
        self.pool.kpool_use_compress = True
        k, v = self.pool.get_kv_buffer(0)
        self.assertEqual(k.shape[1], self.pool.page_size // 4)
        self.assertEqual(v.shape[1], self.pool.page_size // 4)

    def test_mla_kv_buffer_gathers_split_halves(self):
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        self.pool.k_buffer[0].fill_(1.0)
        self.pool.v_buffer[0].fill_(2.0)
        knope, krope = self.pool.get_mla_kv_buffer(_layer(0), torch.tensor([0, 1]))
        self.assertEqual(knope.shape, (2, 1, self.pool.kv_lora_rank))
        self.assertEqual(krope.shape, (2, 1, self.pool.qk_rope_head_dim))
        self.assertTrue(torch.all(knope == 1.0))
        self.assertTrue(torch.all(krope == 2.0))

    def test_mla_kv_buffer_casts(self):
        knope, krope = self.pool.get_mla_kv_buffer(
            _layer(0), torch.tensor([0]), dst_dtype=torch.float32
        )
        self.assertEqual(knope.dtype, torch.float32)
        self.assertEqual(krope.dtype, torch.float32)

    def test_native_buffers(self):
        native = self.pool._mla_native_buffers()
        self.assertIs(native.k, self.pool.k_buffer)
        self.assertIs(native.index_k, self.pool.index_k_buffer)
        self.assertEqual(native.index_layer_indices, (0, 1))

    def test_buffer_info(self):
        info = self.pool._mla_buffer_info()
        self.assertIsInstance(info.buffers, MLASplitBuffers)
        self.assertIs(info.buffers.k, self.pool.k_buffer)
        self.assertIsNotNone(self.pool.kv_cache_dim)
        self.assertIsNotNone(self.pool.kr_cache_dim)
        self.assertEqual(
            info.kv_cache_dim, self.pool.kv_cache_dim + self.pool.kr_cache_dim
        )

    def test_size_bytes(self):
        self.assertGreater(self.pool.get_kv_size_bytes(), 0)

    def test_state_buf_infos_without_index(self):
        pool = _mla_make_mla()
        self.assertEqual(pool.get_state_buf_infos(), ([], [], []))

    def test_state_buf_infos_with_index(self):
        ptrs, lens, items = self.pool.get_state_buf_infos()
        self.assertEqual(len(ptrs), self.pool.num_indexer_layers)

    def test_tail_buf_infos_disabled(self):
        self.assertEqual(self.pool.get_compress_tail_buf_infos(), ([], [], []))

    def test_tail_buffers_and_infos(self):
        self.pool.kpool_use_compress = True
        self.pool._compress_tail_k = [torch.zeros(2, 4, 32), torch.zeros(0, 4, 32)]
        self.pool._compress_tail_score = [torch.zeros(2, 4, 32), torch.zeros(0, 4, 32)]
        k, score = self.pool.get_compress_tail_buffers(0)
        self.assertIs(k, self.pool._compress_tail_k[0])
        self.assertIs(score, self.pool._compress_tail_score[0])
        _, _, items = self.pool.get_compress_tail_buf_infos()
        # Zero-row (skipped) layers report a zero item length.
        self.assertEqual(items[1], 0)
        self.assertGreater(self.pool.get_kv_size_bytes(), 0)

    def test_tail_buffers_require_compress(self):
        with self.assertRaises(AssertionError):
            self.pool.get_compress_tail_buffers(0)

    def test_disagg_configuration_keeps_indexer_state_replicated(self):
        args = SimpleNamespace()
        self.pool.configure_pd_dcp(args)
        self.assertEqual(args.kv_buf_groups, 2)
        self.assertTrue(args.dsa_index_k_replicated_on_decode)
        self.assertEqual(self.pool.get_kv_layer_ids(), [0, 1, 0, 1])
        self.assertEqual(self.pool.get_state_layer_ids(), [0, 1])

    def test_contiguous_buf_infos(self):
        ptrs, lens, items = self.pool.get_contiguous_buf_infos()
        self.assertEqual(len(ptrs), len(items))
        self.assertGreater(len(ptrs), 0)

    def test_copy_indices_localizes_under_dcp(self):
        indices = torch.tensor([0, 1, 2, 3])
        self.assertIs(self.pool._copy_indices_for_buffer(indices, False), indices)
        self.pool.dcp_size = 2
        with patch.object(
            pool_mod,
            "localize_dcp_indices",
            MagicMock(return_value=torch.tensor([-1, 1])),
        ):
            out = self.pool._copy_indices_for_buffer(indices, False)
        self.assertTrue(torch.equal(out, torch.tensor([1])))


class TestMLASetKvBuffer(CustomTestCase):
    def test_combined_buffer_write(self):
        pool = _mla_make_mla(use_combined_kv_buffer=True)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                torch.zeros(1, pool.qk_rope_head_dim),
            )
        dst = scatter_mock.call_args.args[0]
        self.assertIsNotNone(pool.kv_cache_dim)
        self.assertIsNotNone(pool.kr_cache_dim)
        self.assertEqual(dst.shape[-1], pool.kv_cache_dim + pool.kr_cache_dim)

    def _cp_pool(self, dtype):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.dsa_kv_cache_store_c8 = True
        pool.enable_sparsity_driven_kv_offload = False
        pool.start_layer, pool.dtype = 0, dtype
        pool.kv_lora_rank, pool.qk_rope_head_dim = 512, 64
        pool.quant_block_size, pool.kv_cache_dim = 128, 656
        pool.k_buffer = torch.zeros(1, 66, 656, dtype=dtype)
        pool.v_buffer = pool.k_buffer
        return pool

    def test_cp_requires_native_cache_before_gather(self):
        pool = self._cp_pool(torch.int8)
        pool.k_buffer = None
        with self.assertRaisesRegex(RuntimeError, "Native NPU MLA device KV cache"):
            pool.try_store_cp_dsa_kv(_layer(), SimpleNamespace(), None, None)

    def test_cp_packed_cache_matches_full_sequence(self):
        from itertools import product

        from sglang.srt.layers.cp import interleave, zigzag

        strategies = (interleave.InterleaveCPStrategy, zigzag.ZigzagCPStrategy)
        for cls, dtype, size, tokens in product(
            strategies, (torch.int8, torch.float8_e4m3fn), (2, 4, 8, 16), (32, 33)
        ):
            with self.subTest(strategy=cls.name, dtype=dtype, size=size, tokens=tokens):
                self._check_cp_cache(cls(size), dtype, tokens)

    def _check_cp_cache(self, strategy, dtype, tokens):
        from sglang.srt.layers.cp import base, interleave, zigzag

        def quant(x, dst_type):
            scale = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1) / 127
            return (x.float() / scale).round().to(dst_type), scale

        def scatter(cache, indices, updates):
            cache.view(torch.uint8)[indices.flatten()] = updates.view(torch.uint8)

        size = strategy.cp_size
        pool = self._cp_pool(dtype)
        rng = torch.Generator().manual_seed(61451)
        kv = torch.randn(tokens, 1, 576, generator=rng).bfloat16()
        loc = torch.arange(2 * tokens - 1, 0, -2)
        meta = SimpleNamespace(total_seq_lens=tokens, gather_index=None)
        if strategy.name == "interleave":
            shards = [kv[r::size] for r in range(size)]
        else:
            chunks = kv.tensor_split(2 * size)
            pairs = [(r, 2 * size - 1 - r) for r in range(size)]
            shards = [torch.cat([chunks[i], chunks[j]]) for i, j in pairs]
            ids = [i for pair in pairs for i in pair]
            meta.reverse_split_len = [len(chunks[i]) for i in ids]
            meta.cp_reverse_index = [ids.index(i) for i in range(2 * size)]

        lengths = list(map(len, shards))
        width = max(lengths) + tokens % 2
        meta.per_rank_logical_token = lengths
        meta.per_rank_actual_token = [width] * size
        batch = SimpleNamespace(attn_cp_metadata=meta, out_cache_loc=loc)

        # Simulate peers, but use the actual packed collective input for the last rank.
        def gather(out, local):
            self.assertEqual(local.dtype, torch.uint8)
            blocks = out.view(size, -1, 656).zero_()
            for block, shard in zip(blocks, shards[:-1]):
                packed = pool._pack_dsa_quant_kv_cache(*shard.split([512, 64], dim=-1))
                block[: len(shard)].copy_(packed.view(torch.uint8))
            blocks[-1].copy_(local)

        group = SimpleNamespace(all_gather_into_tensor=gather)
        parallel = SimpleNamespace(attn_cp_rank=size - 1, attn_cp_group=group)
        with (
            patch.object(pool_mod, "dynamic_quant", quant, create=True),
            patch.object(pool, "_scatter_cache", side_effect=scatter) as write,
            patch.object(base, "get_cp_strategy", return_value=strategy),
            patch.object(base, "get_parallel", return_value=parallel),
            patch.object(interleave, "get_parallel", return_value=parallel),
            patch.object(zigzag, "get_parallel", return_value=parallel),
            patch.object(
                interleave, "use_symmetric_memory", return_value=nullcontext()
            ),
            patch.object(interleave, "is_allocation_symmetric", return_value=False),
            patch.object(interleave, "attn_cp_all_gather_into_tensor", gather),
        ):
            pool.set_kv_buffer(_layer(), loc, *kv.split([512, 64], dim=-1))
            expected = pool.k_buffer.view(torch.uint8).clone()
            pool.k_buffer.zero_()
            write.reset_mock()
            local = kv.new_full((width, 1, 576), 42)
            local[: lengths[-1]].copy_(shards[-1])
            self.assertTrue(
                pool.try_store_cp_dsa_kv(
                    _layer(), batch, *local.split([512, 64], dim=-1)
                )
            )
            write.assert_called_once()
            torch.testing.assert_close(pool.k_buffer.view(torch.uint8), expected)

    def test_fp8_pack_write(self):
        kv_lora_rank = 128
        kv_cache_dim = kv_lora_rank + kv_lora_rank // 128 * 4 + 8 * 2
        # The packed FP8 DSA KV record is gated on an arch35 SoC probe.
        with (
            patch.object(pool_mod, "is_npu_arch35", return_value=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
        ):
            pool = _mla_make_mla(
                dtype=torch.float8_e4m3fn,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=8,
                kv_cache_dim=kv_cache_dim,
                index_head_dim=128,
            )
        quantized = torch.zeros(1, kv_lora_rank, dtype=torch.int8)
        scale = torch.ones(1, 1, dtype=torch.float32)
        with (
            patch.object(
                pool_mod,
                "dynamic_quant",
                return_value=(quantized, scale),
                create=True,
            ) as dynamic_quant_mock,
            patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock,
        ):
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, kv_lora_rank + 8),
                None,
            )
        dynamic_quant_mock.assert_called_once()
        dst = scatter_mock.call_args.args[0]
        self.assertEqual(dst.shape[-1], kv_cache_dim)

    def test_pack_dsa_fp8_kv_cache_shape(self):
        kv_lora_rank = 128
        kv_cache_dim = kv_lora_rank + 4 + 16
        # The packed FP8 DSA KV record is gated on an arch35 SoC probe.
        with (
            patch.object(pool_mod, "is_npu_arch35", return_value=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
        ):
            pool = _mla_make_mla(
                dtype=torch.float8_e4m3fn,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=8,
                kv_cache_dim=kv_cache_dim,
                index_head_dim=128,
            )
        with patch.object(
            pool_mod,
            "dynamic_quant",
            return_value=(
                torch.zeros(128, dtype=torch.int8),
                torch.ones(1, 1, dtype=torch.float32),
            ),
            create=True,
        ):
            packed = pool._pack_dsa_quant_kv_cache(
                torch.zeros(1, kv_lora_rank), torch.zeros(1, 8)
            )
        self.assertEqual(packed.dtype, torch.float8_e4m3fn)
        self.assertEqual(packed.numel(), kv_cache_dim)

    def test_set_index_k_buffer(self):
        pool = _mla_make_mla(index_head_dim=32, index_size=256)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_index_k_buffer(1, torch.tensor([0, 1]), torch.zeros(2, 32))
        dst = scatter_mock.call_args.args[0]
        self.assertEqual(dst.shape[-1], 32)

    def test_set_index_k_buffer_int8_requires_matching_dtype(self):
        pool = _mla_make_mla(index_head_dim=32, index_size=256)
        pool.indexer_kv_store_int8 = True
        pool.index_k_store_dtype = torch.int8
        with self.assertRaises(AssertionError):
            pool.set_index_k_buffer(0, torch.tensor([0]), torch.zeros(1, 32))

    def test_set_index_k_scale_buffer_mxfp8(self):
        pool = _mla_make_mla(index_head_dim=32, index_size=256)
        pool.indexer_quant_mode = QUANT_MODE_MXFP8
        pool.index_k_scale_buffer = torch.zeros(2, 4, 1, 2, dtype=torch.uint8)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_index_k_scale_buffer(
                0, torch.tensor([0]), torch.ones(2, dtype=torch.uint8)
            )
        self.assertEqual(scatter_mock.call_args.args[2].dtype, torch.uint8)
        with self.assertRaises(AssertionError):
            pool.set_index_k_scale_buffer(
                0, torch.tensor([0]), torch.ones(2, dtype=torch.float32)
            )

    def test_get_index_k_scale_buffer(self):
        pool = _mla_make_mla(index_head_dim=32, index_size=256)
        pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        self.assertEqual(
            pool.get_index_k_scale_buffer(1).data_ptr(),
            pool.index_k_scale_buffer[1].data_ptr(),
        )


def _cpu_copy_make_mla(**overrides):
    args: dict[str, Any] = dict(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        kv_lora_rank=64,
        qk_rope_head_dim=8,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        index_head_dim=32,
        index_size=256,
    )
    args.update(overrides)
    with (
        patch.object(KVCache, "__init__", _init_cache),
        patch.object(NPUMLATokenToKVPool, "_finalize_allocation_log", MagicMock()),
        patch.object(pool_mod, "get_bool_env_var", return_value=False),
        patch.object(
            pool_mod,
            "get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=1, attn_dcp_rank=0),
        ),
        patch.object(
            pool_mod.envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD,
            "get",
            return_value=False,
        ),
    ):
        return NPUMLATokenToKVPool(**args)


class TestLayerBufferViews(CustomTestCase):
    def setUp(self):
        self.pool = _cpu_copy_make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_kv_cache_layer_buffers_flatten_pages(self):
        buffers = self.pool._get_kv_cache_layer_buffers(0)
        self.assertEqual(len(buffers), 2)
        rows = (self.pool.size // self.pool.page_size + 1) * self.pool.page_size
        self.assertEqual(buffers[0].shape[0], rows)
        self.assertEqual(buffers[0].shape[-1], self.pool.kv_cache_dim)

    def test_kv_cache_layer_buffers_fp8_as_bytes(self):
        self.pool.dsa_kv_cache_store_c8 = True
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        self.pool.k_buffer = self.pool.k_buffer.to(torch.uint8).view(
            torch.float8_e4m3fn
        )
        self.pool.v_buffer = self.pool.v_buffer.to(torch.uint8).view(torch.bfloat16)
        buffers = self.pool._get_kv_cache_layer_buffers(0)
        self.assertEqual(buffers[0].dtype, torch.uint8)
        # Non-fp8 buffers are left untouched.
        self.assertEqual(buffers[1].dtype, torch.bfloat16)

    def test_cpu_offload_buffers_include_index_and_scale(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        buffers = self.pool._get_cpu_offload_layer_buffers(0)
        # k, v, index_k, index_scale
        self.assertEqual(len(buffers), 4)

    def test_cpu_offload_buffers_skip_index_for_non_indexer_layer(self):
        self.pool.indexer_layer_id_to_slot = {1: 0}
        buffers = self.pool._get_cpu_offload_layer_buffers(0)
        self.assertEqual(len(buffers), 2)

    def test_index_cache_layer_buffers_missing_slot(self):
        self.pool.indexer_layer_id_to_slot = {1: 0}
        self.assertEqual(self.pool._get_index_cache_layer_buffers(0), [])

    def test_index_cache_layer_buffers_with_scale(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        buffers = self.pool._get_index_cache_layer_buffers(0)
        self.assertEqual(len(buffers), 2)


class TestChunkedCopies(CustomTestCase):
    def setUp(self):
        self.pool = _cpu_copy_make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_chunk_copy_npu_to_cpu_uses_per_layer_slot_scope(self):
        k = torch.arange(4).view(4, 1)
        v = torch.arange(4).view(4, 1) + 10
        out = self.pool._chunk_copy_npu_to_cpu(
            [[k, v], [None, v]],
            torch.tensor([0, 2]),
            [[False, False], [True, True]],
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 1)  # one chunk of two indices
        self.assertEqual(len(out[1][0]), 1)  # None dropped

    def test_kv_cache_copy_roundtrip(self):
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        flat_k = self.pool.k_buffer[0].flatten(0, 1)
        flat_v = self.pool.v_buffer[0].flatten(0, 1)
        flat_k.fill_(3.0)
        flat_v.fill_(5.0)
        indices = torch.tensor([0, 1, 3])
        cpu = _detach(self.pool._get_kv_cache_cpu_copy(indices))
        flat_k.zero_()
        flat_v.zero_()
        self.pool._load_kv_cache_cpu_copy(cpu, indices)
        self.assertTrue(torch.all(flat_k[indices] == 3.0))
        self.assertTrue(torch.all(flat_v[indices] == 5.0))
        self.assertTrue(torch.all(flat_k[2] == 0))

    def test_index_cache_copy_roundtrip(self):
        self.assertIsNotNone(self.pool.index_k_buffer)
        flat_index = self.pool.index_k_buffer[0].flatten(0, 1)
        flat_index.fill_(7.0)
        indices = torch.tensor([0, 1, 2])
        cpu = _detach(self.pool._get_index_cache_cpu_copy(indices))
        self.assertEqual(len(cpu), self.pool.layer_num)
        flat_index.zero_()
        self.pool._load_index_cache_cpu_copy(cpu, indices)
        self.assertTrue(torch.all(flat_index[indices] == 7.0))

    def test_index_cache_copy_skips_layers_without_slot(self):
        self.pool.indexer_layer_id_to_slot = {0: 0}
        cpu = self.pool._get_index_cache_cpu_copy(torch.tensor([0]))
        # Layer 1 has no index buffer, so its chunk list stays empty.
        self.assertEqual(cpu[1], [])


class TestTailCopies(CustomTestCase):
    def setUp(self):
        self.pool = _cpu_copy_make_mla()
        self.pool.kpool_use_compress = True
        self.pool._compress_tail_k = [torch.full((2, 4, 32), 1.0)]
        self.pool._compress_tail_score = [torch.full((2, 4, 32), 2.0)]

    def test_kpool_tail_rows_and_none_for_skipped(self):
        rows = self.pool._kpool_tail_rows(0)
        self.assertEqual(len(rows), 2)
        self.assertTrue(torch.all(rows[0] == 1.0))
        self.pool._compress_tail_k = [torch.zeros(0, 4, 32)]
        rows = self.pool._kpool_tail_rows(0)
        self.assertIsNone(rows[0])

    def test_tail_copy_roundtrip(self):
        self.assertIsNotNone(self.pool._compress_tail_k)
        self.assertIsNotNone(self.pool._compress_tail_score)
        cpu = _detach(self.pool._get_tail_cpu_copy(1))
        self.pool._compress_tail_k[0].zero_()
        self.pool._compress_tail_score[0].zero_()
        self.pool._load_tail_cpu_copy(cpu, 1)
        self.assertTrue(torch.all(self.pool._compress_tail_k[0][1] == 1.0))
        self.assertTrue(torch.all(self.pool._compress_tail_score[0][1] == 2.0))

    def test_tail_copy_skips_none_rows(self):
        self.pool._compress_tail_k = [torch.zeros(0, 4, 32)]
        cpu = self.pool._get_tail_cpu_copy(0)
        self.assertIsNone(cpu[0])
        self.pool._load_tail_cpu_copy(cpu, 0)


class TestPoolLevelCopies(CustomTestCase):
    def setUp(self):
        self.pool = _cpu_copy_make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_get_cpu_copy_without_tail(self):
        assert self.pool.k_buffer is not None
        self.pool.k_buffer[0].fill_(4.0)
        with _torch_npu_ns():
            snapshot = self.pool.get_cpu_copy(torch.tensor([0, 1]))
        self.assertEqual(set(snapshot), {"kv", "index"})

    def test_get_and_load_cpu_copy_with_tail(self):
        self.pool.kpool_use_compress = True
        self.pool._compress_tail_k = [torch.full((2, 4, 32), 6.0)]
        self.pool._compress_tail_score = [torch.full((2, 4, 32), 7.0)]
        assert self.pool.k_buffer is not None
        flat_k = self.pool.k_buffer[0].flatten(0, 1)
        flat_k.fill_(4.0)
        indices = torch.tensor([0, 1])
        with _torch_npu_ns():
            snapshot = _detach(self.pool.get_cpu_copy(indices, req_pool_index=1))
            self.assertIn("tail", snapshot)
            flat_k.zero_()
            self.assertIsNotNone(self.pool.index_k_buffer)
            self.pool.index_k_buffer[0].zero_()
            self.pool._compress_tail_k[0].zero_()
            self.pool.load_cpu_copy(snapshot, indices, req_pool_index=1)
        self.assertTrue(torch.all(flat_k[indices] == 4.0))
        self.assertTrue(torch.all(self.pool._compress_tail_k[0][1] == 6.0))


class TestNPUMLAPoolSetBuffer(CustomTestCase):
    def test_npu_mla_pool_set_mla_kv_buffer(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool._raise_if_native_kv_cache_disabled = MagicMock()
        pool._set_kv_buffer_npu = MagicMock()

        layer = SimpleNamespace(layer_id=5)
        loc = torch.tensor([1, 3], dtype=torch.int64)
        k_nope = torch.zeros((2, 16), dtype=torch.bfloat16)
        k_rope = torch.zeros((2, 8), dtype=torch.bfloat16)

        pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope)
        pool._raise_if_native_kv_cache_disabled.assert_called_once_with()
        args = pool._set_kv_buffer_npu.call_args.args
        self.assertIs(args[0], layer)
        self.assertEqual(args[1], 5)
        torch.testing.assert_close(args[2], loc)
        self.assertIs(args[3], k_nope)
        self.assertIs(args[4], k_rope)

        pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope, layer_id_override=9)
        self.assertEqual(pool._set_kv_buffer_npu.call_args.args[1], 9)

        pool._set_kv_buffer_npu.reset_mock()
        pool._raise_if_native_kv_cache_disabled.side_effect = RuntimeError("disabled")
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope)
        pool._set_kv_buffer_npu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
