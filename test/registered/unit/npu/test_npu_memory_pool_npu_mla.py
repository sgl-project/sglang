"""Unit tests for the NPU MLA and DSA KV memory pools."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPool,
    NPUMLATokenToKVPool,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers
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


def _make_mla(**overrides):
    return _factory(NPUMLATokenToKVPool)(**overrides)


def _make_dsa(**overrides):
    return _factory(NPUDSATokenToKVPool)(**overrides)


def _layer(layer_id: int = 0, scheme: Any = None) -> RadixAttention:
    """A RadixAttention carrying only the attributes the pool code reads.

    Built with ``object.__new__`` so the device-bound ``__init__`` never runs.
    """
    layer = object.__new__(RadixAttention)
    setattr(layer, "layer_id", layer_id)
    if scheme is not None:
        setattr(layer, "scheme", scheme)
    return layer


class TestMLAConstruction(CustomTestCase):
    def test_buffers_and_layer_ids(self):
        pool = _make_mla()
        self.assertIsNotNone(pool.k_buffer)
        self.assertEqual(pool.k_buffer.shape[0], 2)
        self.assertIsNone(pool.index_k_buffer)
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1])
        self.assertEqual(pool.get_state_layer_ids(), [])

    def test_index_buffers_and_layer_ids(self):
        pool = _make_mla(index_head_dim=32, index_size=256)
        self.assertIsNotNone(pool.index_k_buffer)
        self.assertEqual(pool.index_k_buffer.shape[0], 2)
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1, 0, 1])
        self.assertEqual(pool.get_state_layer_ids(), [0, 1])

    def test_rejects_fp4_indexer(self):
        with self.assertRaises(ValueError):
            _make_mla(use_fp4_indexer=True)

    def test_rejects_kpool_without_compress(self):
        with self.assertRaises(AssertionError):
            _make_mla(index_kpool=4, index_kpool_compress=False)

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
        self.pool = _make_mla(index_head_dim=32, index_size=256)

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
        pool = _make_mla()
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
        pool = _make_mla()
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

    def test_disagg_layout(self):
        layout = self.pool.get_dcp_remote_decode_layout()
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertEqual(len(layout), len(self.pool.k_buffer) * 2 + 2)
        self.assertTrue(all(isinstance(x, bool) for x in layout))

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
    def test_split_write_with_rope(self):
        pool = _make_mla()
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank + pool.qk_rope_head_dim),
                None,
            )
        self.assertEqual(scatter_mock.call_count, 2)

    def test_split_write_without_rope(self):
        pool = _make_mla(qk_rope_head_dim=0)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                None,
            )
        # Only the latent half is written when the RoPE cache is zero-width.
        self.assertEqual(scatter_mock.call_count, 1)

    def test_combined_buffer_write(self):
        pool = _make_mla(use_combined_kv_buffer=True)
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

    def test_fia_nz_write(self):
        # FIA NZ tiles need a head dim divisible by the 16-element tile.
        pool = _make_mla(qk_rope_head_dim=16)
        pool.use_fia_nz = True
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                _layer(),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                torch.zeros(1, pool.qk_rope_head_dim),
            )
        # K and RoPE each scatter their tiles.
        self.assertEqual(scatter_mock.call_count, 2)

    def test_modelslim_scheme_quantizes(self):
        pool = _make_mla()
        layer = _layer(scheme=SimpleNamespace(quantize_cache=lambda k, v: (k, v, None)))
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_kv_buffer(
                layer,
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                torch.zeros(1, pool.qk_rope_head_dim),
            )
        self.assertEqual(scatter_mock.call_count, 2)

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
            pool = _make_mla(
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
            pool = _make_mla(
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
        pool = _make_mla(index_head_dim=32, index_size=256)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_index_k_buffer(1, torch.tensor([0, 1]), torch.zeros(2, 32))
        dst = scatter_mock.call_args.args[0]
        self.assertEqual(dst.shape[-1], 32)

    def test_set_index_k_buffer_int8_requires_matching_dtype(self):
        pool = _make_mla(index_head_dim=32, index_size=256)
        pool.indexer_kv_store_int8 = True
        pool.index_k_store_dtype = torch.int8
        with self.assertRaises(AssertionError):
            pool.set_index_k_buffer(0, torch.tensor([0]), torch.zeros(1, 32))

    def test_set_index_k_scale_buffer(self):
        pool = _make_mla(index_head_dim=32, index_size=256)
        pool.index_k_scale_dtype = torch.float32
        pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        with patch.object(pool_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool.set_index_k_scale_buffer(
                0, torch.tensor([0]), torch.ones(1, dtype=torch.float32)
            )
        scatter_mock.assert_called_once()

    def test_get_index_k_scale_buffer(self):
        pool = _make_mla(index_head_dim=32, index_size=256)
        pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        self.assertEqual(
            pool.get_index_k_scale_buffer(1).data_ptr(),
            pool.index_k_scale_buffer[1].data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
