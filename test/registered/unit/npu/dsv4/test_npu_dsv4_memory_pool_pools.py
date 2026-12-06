"""Unit tests for pool classes in sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool."""

import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

# The pool imports NPU-only libraries at module scope, and the fake quant path
# carries real behavior because its width decides the FP8 row shape.
_QUANT_PATH = SimpleNamespace(packed_dim=MagicMock(return_value=608))
_MEM_CACHE = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
setattr(_MEM_CACHE, "kv_compress_epilog", MagicMock())
setattr(_MEM_CACHE, "kv_compress_epilog_v2", MagicMock())
setattr(_MEM_CACHE, "scatter_nd_update_", MagicMock())
setattr(_MEM_CACHE, "get_npu_kv_quant_path", MagicMock(return_value=_QUANT_PATH))

# Stubs are installed only where the packages are missing, so the real ones win
# on NPU runners.
maybe_stub_modules(
    "torch_npu",
    "sgl_kernel_npu",
    modules={"sgl_kernel_npu.operators.mem_cache": _MEM_CACHE},
)

from sglang.srt.hardware_backend.npu.dsv4 import (  # noqa: E402
    dsv4_memory_pool as pool_mod,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    NPUDSV4KVLayout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (  # noqa: E402
    DSV41NPUIndexerPool,
    DSV41NPUSingleKVPool,
    NPUCompressStatePool,
    NPUDeepSeekV4IndexerPool,
    NPUDeepSeekV4SingleKVPool,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (  # noqa: E402
    DeepSeekV4SingleKVPool,
)

_SINGLE_KV_ARGS = dict(
    size=256,
    page_size=128,
    dtype=torch.bfloat16,
    qk_nope_head_dim=512,
    qk_rope_head_dim=64,
    layer_num=2,
    device="cpu",
    enable_memory_saver=False,
)


def _make_single(layout, **overrides):
    kwargs = dict(_SINGLE_KV_ARGS)
    kwargs.update(overrides)
    return NPUDeepSeekV4SingleKVPool(**kwargs, layout=layout, kernel_page_size=128)


def _make_v41_single(layout, **overrides):
    kwargs = dict(_SINGLE_KV_ARGS)
    kwargs.update(overrides)
    return DSV41NPUSingleKVPool(**kwargs, layout=layout, kernel_page_size=128)


class TestNPUSingleKVPool(CustomTestCase):
    def test_bf16_buffer_is_pa_nd(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        # (size + kps + 1) // kps pages, packed K_nope + RoPE row.
        self.assertEqual(pool.kv_buffer[0].shape, (3, 128, 1, 576))
        self.assertEqual(pool.kv_buffer[0].dtype, torch.bfloat16)
        self.assertEqual(pool.bytes_per_page_padded, 128 * 576 * 2)
        info = pool.paged_buffer_info()
        self.assertEqual(info.page_slots, 128)
        self.assertEqual(info.layout, "pa_nd")

    def test_paged_buffer_info_falls_back_for_non_bf16_store(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        pool.store_dtype = torch.float16
        info = pool.paged_buffer_info()
        # The shared base path keeps the pool's own kv_layout/page_size.
        self.assertEqual(info.page_slots, pool.page_size)
        self.assertEqual(info.layout, pool.kv_layout.value)

    def test_fp8_layout_uses_quant_path_width(self):
        pool = _make_single(NPUDSV4KVLayout.V4_FP8)
        self.assertEqual(pool.kv_buffer[0].shape[-1], 608)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.float8_e4m3fn)

    def test_arch35_packed_kv_dim(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        self.assertEqual(pool.dsv4_arch35_packed_kv_dim, 608)

    def test_create_buffer_falls_back_for_non_bf16(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        pool.store_dtype = torch.float16
        with patch.object(
            DeepSeekV4SingleKVPool, "create_buffer", MagicMock(return_value="base")
        ) as base:
            self.assertEqual(pool.create_buffer(num_pages=3), "base")
        base.assert_called_once_with(num_pages=3)


class TestDSV41NPUSingleKVPool(CustomTestCase):
    def test_swa_fp8_row(self):
        pool = _make_v41_single(NPUDSV4KVLayout.V41_SWA_FP8)
        # 576 data + 2 * 18 bf16 scales, aligned to 32 -> 640 bytes.
        self.assertEqual(pool.kv_buffer[0].shape[-1], 640)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.dsv41_row_bytes, 640)

    def test_cmp_fp4_row(self):
        pool = _make_v41_single(NPUDSV4KVLayout.V41_CMP_FP4)
        # Packed fp4 data (576 // 2) + 2 * 18 bf16 scales, aligned to 32.
        self.assertEqual(pool.kv_buffer[0].shape[-1], 384)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.uint8)
        self.assertEqual(pool.dsv41_row_bytes, 384)

    def test_rejects_v4_layout(self):
        with self.assertRaises(AssertionError):
            _make_v41_single(NPUDSV4KVLayout.V4_BF16)


class TestNPUCompressStatePool(CustomTestCase):
    def _make(self, ratio, **overrides: Any):
        kwargs: dict[str, Any] = dict(
            size=16,
            overlap=ratio == 4,
            head_dim=64,
            dtype=torch.float32,
            device="cpu",
            enable_memory_saver=False,
            ratio=ratio,
            ring_size=4,
            request_scoped=ratio == 128,
            swa_page_size=128,
        )
        kwargs.update(overrides)
        return NPUCompressStatePool(**kwargs)

    def test_ratio4_layout(self):
        pool = self._make(4)
        # dummy loc is the last physical row of the ring-extended pool.
        self.assertEqual(pool.dummy_state_loc, pool._size - 1)
        self.assertEqual(pool.state_cache_3d.shape[1:], (4, 256))

    def test_ratio128_clears_score_buffer(self):
        pool = self._make(128)
        self.assertEqual(pool.dummy_state_loc, pool._size - 1)
        # Cold request banks are cleared: KV zeroed, scores -inf.
        self.assertFalse(torch.any(pool.kv_score_buffer.kv))
        self.assertTrue(torch.all(torch.isneginf(pool.kv_score_buffer.score)))

    def test_ratio_and_dtype_guards(self):
        for case, overrides in (
            ("invalid_ratio", {"ratio": 2}),
            ("invalid_dtype", {"dtype": torch.bfloat16}),
            ("invalid_ring_size", {"ring_size": 0}),
        ):
            with self.subTest(case=case):
                ratio = overrides.pop("ratio", 4)
                with self.assertRaises(AssertionError):
                    self._make(ratio, **overrides)

    def test_invalid_locations_map_to_dummy(self):
        pool = self._make(4)
        out = pool._replace_invalid_with_dummy(torch.tensor([-1, 5]))
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 5])))

    def test_translate_from_swa_loc_replaces_negative(self):
        pool = self._make(4)
        out = pool.translate_from_swa_loc_to_state_loc(torch.tensor([-1, 0, 129]))
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 0, 5])))

    def test_translate_from_req_position_replaces_negative(self):
        pool = self._make(128)
        out = pool.translate_from_req_position_to_state_loc(
            torch.tensor([0, 1]), torch.tensor([-1, 1])
        )
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 5])))


class TestNPUIndexerPool(CustomTestCase):
    def _make(self, cls=NPUDeepSeekV4IndexerPool, **overrides):
        kwargs = dict(
            size=16,
            page_size=128,
            dtype=torch.bfloat16,
            index_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            use_fp4_indexer=False,
        )
        kwargs.update(overrides)
        return cls(**kwargs, kernel_page_size=128)

    def test_arch35_fp8_rows(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=True):
            pool = self._make()
        self.assertIsNone(pool.index_k_with_scale_buffer)
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.index_scale_buffer[0].dtype, torch.float32)
        self.assertEqual(pool.index_k_buffer[0].shape, (1, 128, 1, 128))

    def test_pre_arch35_int8_rows(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=False):
            pool = self._make()
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.int8)
        self.assertEqual(pool.index_scale_buffer[0].dtype, torch.float16)

    def test_v41_fp4_rows(self):
        # The V4.1 packed-fp4 index row is selected by arch35, not by the
        # ``use_fp4_indexer`` argument (A3 keeps the unquantized BF16 row).
        with patch.object(pool_mod, "is_npu_arch35", return_value=True):
            pool = self._make(DSV41NPUIndexerPool, use_fp4_indexer=True)
        # Packed fp4: 128 // 2 data bytes and 128 // 32 e8m0 scales.
        self.assertEqual(pool.index_k_buffer[0].shape[-1], 64)
        self.assertEqual(pool.index_scale_buffer[0].shape[-1], 4)
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.uint8)

    def test_v41_rejects_zero_head_dim(self):
        with self.assertRaises(AssertionError):
            self._make(DSV41NPUIndexerPool, index_head_dim=0, use_fp4_indexer=True)

    def test_accessors_and_info(self):
        pool = self._make()
        self.assertTrue(pool.has_npu_storage)
        self.assertEqual(
            pool.get_index_k(1).data_ptr(), pool.index_k_buffer[1].data_ptr()
        )
        self.assertEqual(
            pool.get_index_scale(0).data_ptr(),
            pool.index_scale_buffer[0].data_ptr(),
        )
        info = pool.indexer_buffer_info()
        self.assertEqual(info.key.page_slots, 128)
        self.assertIsNotNone(info.scale)
        self.assertEqual(info.scale.page_slots, 128)
        with self.assertRaises(NotImplementedError):
            pool.get_index_k_with_scale_buffer(0)

    def test_contiguous_page_row_buffers(self):
        pool = self._make()
        rows = pool.contiguous_page_row_buffers()
        self.assertEqual(len(rows), 2 * pool.layer_num)
        self.assertTrue(all(row.dtype == torch.uint8 for row in rows))
        self.assertEqual(rows[0].dim(), 2)

    def test_set_index_k_scale(self):
        pool = self._make()
        with self.subTest(has_scale=True):
            with patch.object(pool_mod, "scatter_nd_update_") as scatter:
                pool.set_index_k_scale(
                    0,
                    torch.tensor([0, 1]),
                    torch.zeros(2, 128),
                    torch.zeros(2, 1, dtype=torch.float32),
                )
            self.assertEqual(scatter.call_count, 2)
            k_call, scale_call = scatter.call_args_list
            self.assertEqual(
                (k_call.args[1].shape, k_call.args[1].dtype), ((2, 1), torch.int64)
            )
            self.assertEqual(k_call.args[2].shape, (2, 1, 128))
            self.assertEqual(scale_call.args[1].shape, (2, 1))
            self.assertEqual(scale_call.args[2].shape, (2, 1, 1))
        with self.subTest(has_scale=False):
            with patch.object(pool_mod, "scatter_nd_update_") as scatter:
                pool.set_index_k_scale(0, torch.tensor([0]), torch.zeros(1, 128), None)
            scatter.assert_called_once()
            self.assertEqual(
                (scatter.call_args.args[1].shape, scatter.call_args.args[1].dtype),
                ((1, 1), torch.int64),
            )
            self.assertEqual(scatter.call_args.args[2].shape, (1, 1, 128))

    def test_v41_a3_bf16_write_and_scale_guard(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=False):
            pool = self._make(DSV41NPUIndexerPool, use_fp4_indexer=False)
            # Slot <= 0 stays zeroed (padding page) while slot > 0 receives BF16 rows.
            pool.set_index_k_scale(
                0,
                torch.tensor([-1, 0, 2]),
                torch.ones(3, 128, dtype=torch.bfloat16),
                None,
            )
            flat = pool.index_k_buffer[0].flatten(0, 1)
            self.assertTrue(torch.all(flat[0] == 0.0))
            self.assertTrue(torch.all(flat[2] == 1.0))
            with self.assertRaises(AssertionError):
                pool.set_index_k_scale(
                    0,
                    torch.tensor([1]),
                    torch.ones(1, 128, dtype=torch.bfloat16),
                    torch.ones(1, 1),
                )


if __name__ == "__main__":
    unittest.main()
