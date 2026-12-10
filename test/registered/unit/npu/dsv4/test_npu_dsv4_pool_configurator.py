"""Unit tests for DSV4NPUPoolConfigurator."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv4_pool_configurator import (
    DSV4NPUPoolConfigurator,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DSV41_INDEX_PAGE_SIZE
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")

_MEM_CACHE_STUB = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
_MEM_CACHE_STUB.get_npu_kv_quant_path = lambda: SimpleNamespace(
    packed_dim=lambda nope_dim, rope_dim: nope_dim + rope_dim + 64
)
maybe_stub_modules(
    "sgl_kernel_npu",
    "sgl_kernel_npu.operators",
    modules={"sgl_kernel_npu.operators.mem_cache": _MEM_CACHE_STUB},
)


def _kvc_stub(compress_ratios, *, start_layer=0, end_layer=None):
    if end_layer is None:
        end_layer = len(compress_ratios)
    cfg = SimpleNamespace(
        compress_ratios=compress_ratios,
        qk_nope_head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
    )
    layer_info = SimpleNamespace(start_layer=start_layer, end_layer=end_layer)
    return SimpleNamespace(model_config=cfg, layer_info=layer_info)


class TestDSV4NPUPoolConfigurator(CustomTestCase):
    def test_v4_init_and_row_bytes_a3_and_a5(self):
        kvc = _kvc_stub([0, 0])
        # A3: V4_BF16 -> (576 * 2, 128 * 1 + 1 * 2) = (1152, 130)
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch.object(DSV4PoolConfigurator, "__init__", return_value=None) as init,
        ):
            pc = DSV4NPUPoolConfigurator(kvc)
        self.assertFalse(pc._is_v41)
        self.assertEqual(pc._get_paged_kv_bytes_per_token(0), 576 * 2)
        init.assert_called_once_with(kvc, row_bytes=(576 * 2, 130))

        # A5: V4_FP8 -> packed_dim=640 (1B), indexer=128*1 + 1*4 = 132
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
            patch.object(DSV4PoolConfigurator, "__init__", return_value=None) as init,
        ):
            pc = DSV4NPUPoolConfigurator(kvc)
        self.assertFalse(pc._is_v41)
        self.assertEqual(pc._get_paged_kv_bytes_per_token(0), 640)
        init.assert_called_once_with(kvc, row_bytes=(640, 132))

    def test_v41_init_and_row_bytes_a3_and_a5(self):
        kvc = _kvc_stub([0, 1, 2])
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch.object(DSV4PoolConfigurator, "__init__", return_value=None) as init,
        ):
            pc = DSV4NPUPoolConfigurator(kvc)
        self.assertTrue(pc._is_v41)
        for ratio in (0, 1, 2):
            self.assertEqual(pc._get_paged_kv_bytes_per_token(ratio), 576 * 2)
        init.assert_called_once_with(kvc, row_bytes=(576 * 2, 130))

        swa_dim, swa_dtype = NPUDSV4KVLayout.V41_SWA_FP8.kv_info(512, 64)
        cmp_dim, cmp_dtype = NPUDSV4KVLayout.V41_CMP_FP4.kv_info(512, 64)
        expected_swa = swa_dim * swa_dtype.itemsize
        expected_cmp = cmp_dim * cmp_dtype.itemsize
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
            patch.object(DSV4PoolConfigurator, "__init__", return_value=None) as init,
        ):
            pc = DSV4NPUPoolConfigurator(kvc)
        self.assertTrue(pc._is_v41)
        self.assertEqual(pc._get_paged_kv_bytes_per_token(0), expected_swa)
        self.assertEqual(pc._get_paged_kv_bytes_per_token(1), expected_cmp)
        self.assertEqual(pc._get_paged_kv_bytes_per_token(2), expected_cmp)
        init.assert_called_once_with(kvc, row_bytes=(expected_swa, 132))

    def test_low_ratio_kv_padding_bytes_v4(self):
        pc = object.__new__(DSV4NPUPoolConfigurator)
        pc._is_v41 = False
        pc.swa_cap_tokens = 128
        pc.page_size = 64
        pc.kv_bytes = 1152
        pc.num_layers_total = 2
        pc._npu_dspark_draft_layers = 1
        pc._spec_infl = 1.5
        self.assertEqual(pc._get_low_ratio_kv_padding_bytes(512), 0.0)

        pc.swa_cap_tokens = None
        expected = 64 * 1152 * 3 * 1.5
        self.assertAlmostEqual(pc._get_low_ratio_kv_padding_bytes(512), expected)

    def test_low_ratio_kv_padding_bytes_v41_a3_and_a5(self):
        pc = object.__new__(DSV4NPUPoolConfigurator)
        pc._is_v41 = True
        pc.swa_cap_tokens = 128
        pc.page_size = 64
        pc.kv_bytes = 640
        pc.num_layers_total = 1
        pc._npu_dspark_draft_layers = 0
        pc.low_ratio_index_bytes = 132
        pc._npu_kv_row_bytes = {0: 640, 1: 360, 2: 360}
        pc.num_layers = lambda r: {1: 2, 2: 0}[r]
        pc._spec_infl = 2.0
        pc._npu_low_ratio_bf16 = True

        full_tokens = 256
        swa_pad = 64 * 640 * 1
        index_size = (full_tokens + 64) // 1
        index_rows = (
            (index_size + DSV41_INDEX_PAGE_SIZE + 1) // DSV41_INDEX_PAGE_SIZE
        ) * DSV41_INDEX_PAGE_SIZE
        index_pad = (index_rows - full_tokens // 1) * 132
        expected_unscaled = swa_pad + ((64 // 1) * 360 + index_pad) * 2
        self.assertEqual(
            pc._get_low_ratio_kv_padding_bytes(full_tokens), expected_unscaled
        )

        pc._npu_low_ratio_bf16 = False
        self.assertAlmostEqual(
            pc._get_low_ratio_kv_padding_bytes(full_tokens), expected_unscaled * 2.0
        )


if __name__ == "__main__":
    unittest.main()
