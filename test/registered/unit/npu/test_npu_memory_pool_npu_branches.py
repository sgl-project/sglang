"""Unit tests for NPU KV and MLA memory pool branch paths."""

import sys
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUMHATokenToKOnlyPool,
    NPUMHATokenToKVPool,
    NPUMLATokenToKVPool,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv_cache_dtype import QUANT_MODE_TOKEN_INT8
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")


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


def _make_mla(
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

    def test_store_dtype_prefix_valid_conversion(self):
        pool = _make_mha()
        pool.use_triton_prefix_kv_cache_store = True
        # Same element size keeps the reshape valid after the dtype view.
        pool.store_dtype = torch.int16
        module = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
        setattr(module, "store_kv_cache_prefix_valid", MagicMock())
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
        cache_k = module.store_kv_cache_prefix_valid.call_args.args[2]
        self.assertEqual(cache_k.dtype, torch.int16)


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
            _make_mla(index_head_dim=None, sparse_offload=True)

    def test_int8_dtype_auto_selects_int8_indexer(self):
        # C8 INT8 storage packs 128-wide latent blocks + 4B scale + 16B rope = 148.
        pool = _make_mla(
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
        pool = _make_mla(indexer_quant_mode=QUANT_MODE_TOKEN_INT8, index_head_dim=128)
        self.assertTrue(pool.indexer_kv_store_int8)
        self.assertEqual(pool.index_k_store_dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_dtype, torch.float16)
        self.assertIsNotNone(pool.index_k_scale_buffer)

    def test_modelslim_layout_sets_storage_dtypes(self):
        layout = SimpleNamespace(key_dtype=torch.float16, value_dtype=torch.bfloat16)
        pool = _make_mla(modelslim_cache_layout=layout)
        self.assertEqual(pool.store_dtype, torch.float16)
        self.assertEqual(pool.rope_dtype, torch.bfloat16)

    def test_kpool_compress_allocates_tail_buffers(self):
        pool = _make_mla(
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
        pool = _make_mla(
            parallel=SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=0),
            is_draft_worker=True,
        )
        self.assertEqual(pool.kv_page_padding, 2)
        self.assertEqual(pool.index_page_padding, 2)


class TestMlaBranchPaths(CustomTestCase):
    def setUp(self):
        self.pool = _make_mla()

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
        pool = _make_mla(use_combined_kv_buffer=True)
        entries = pool._get_disagg_buffer_entries()
        self.assertEqual(len(entries), pool.layer_num)

    def test_disagg_entries_fp8_skips_value_half(self):
        self.pool.dsa_kv_cache_store_c8 = True
        entries = self.pool._get_disagg_buffer_entries()
        # K + index buffers only (N layers each), no V half.
        self.assertEqual(len(entries), 2 + self.pool.num_indexer_layers)

    def test_disagg_entries_include_index_scales(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        entries = self.pool._get_disagg_buffer_entries()
        self.assertEqual(len(entries), 2 * 2 + 2 * self.pool.num_indexer_layers)

    def test_fia_nz_zero_width_rope_skips_scatter(self):
        pool = _make_mla(qk_rope_head_dim=0)
        pool.use_fia_nz = True
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                None,
            )
        # Only the latent half is scattered.
        self.assertEqual(scatter_mock.call_count, 1)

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


if __name__ == "__main__":
    unittest.main()
