"""CPU tests for the DeepSeek-V4.1 Ascend FlashMLA integration contracts."""

import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import (
    FlashMLADecodeParams,
    flashmla_attention,
    flashmla_wo_a_scales,
    physical_flashmla_indices,
    require_flashmla,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout as Layout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    select_v41_npu_kv_layout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.dsv4.dsv41_flashmla_kv import (
    pack_flashmla_kv,
    write_flashmla_kv,
)
from sglang.srt.hardware_backend.npu.quantization import dtype_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestFlashMLAKV(unittest.TestCase):
    def test_layout_selection(self):
        flag = envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_DECODE
        for enabled, swa, cmp in (
            (False, Layout.V41_SWA_FP8, Layout.V41_CMP_FP4),
            (True, Layout.V41_FLASHMLA_SWA_FP8, Layout.V41_FLASHMLA_CMP_FP4),
        ):
            with flag.override(enabled):
                self.assertIs(select_v41_npu_kv_layout(True, compressed=False), swa)
                self.assertIs(select_v41_npu_kv_layout(True, compressed=True), cmp)
                self.assertIs(
                    select_v41_npu_kv_layout(False, compressed=True), Layout.V41_BF16
                )
        self.assertEqual(
            Layout.V41_FLASHMLA_SWA_FP8.kv_info(448, 64), (528, torch.uint8)
        )
        self.assertEqual(
            Layout.V41_FLASHMLA_CMP_FP4.kv_info(448, 64), (288, torch.uint8)
        )
        self.assertEqual(
            Layout.V41_FLASHMLA_CMP_FP4.indexer_kv_info(128),
            Layout.V41_CMP_FP4.indexer_kv_info(128),
        )

    def test_fp8_row_payload_and_scale_bytes(self):
        torch.manual_seed(17)
        values = torch.randn(3, 512, dtype=torch.bfloat16)
        values[0, :32].zero_()
        packed = pack_flashmla_kv(values, Layout.V41_FLASHMLA_SWA_FP8)
        expected = torch.empty((3, 528), dtype=torch.uint8)
        for row in range(3):
            for group in range(16):
                data = values[row, group * 32 : (group + 1) * 32].float()
                exponent = math.ceil(
                    math.log2(max(data.abs().max().item() / 448, 1e-4))
                )
                expected[row, group * 32 : (group + 1) * 32] = (
                    (data / 2.0**exponent).to(torch.float8_e4m3fn).view(torch.uint8)
                )
                expected[row, 512 + group] = exponent + 127
        torch.testing.assert_close(packed, expected)

    def test_fp4_row_payload_and_scale_bytes(self):
        # Exactly representable E2M1 values and E4M3 scales, including signs.
        values = torch.tensor([0, -0.5, 1, -1.5, 2, -3, 4, -6] * 2)
        scales = torch.tensor([0.5, 1, 2, 4] * 8)
        kv = (values * scales[:, None]).reshape(1, 512).to(torch.bfloat16)
        codes = torch.tensor([0, 9, 2, 11, 4, 13, 6, 15] * 2 * 32, dtype=torch.uint8)
        packed_codes = codes[::2] | (codes[1::2] << 4)
        cast = Mock(return_value=packed_codes.reshape(1, 256))
        with (
            patch.dict(
                sys.modules, {"torch_npu": SimpleNamespace(npu_dtype_cast=cast)}
            ),
            patch.object(dtype_utils, "_get_float4_e2m1fn_x2_dtype", return_value=296),
        ):
            packed = pack_flashmla_kv(kv, Layout.V41_FLASHMLA_CMP_FP4)
        normalized, dtype = cast.call_args.args
        self.assertEqual(dtype, 296)
        torch.testing.assert_close(normalized, values.repeat(32).reshape(1, 512))
        torch.testing.assert_close(packed[0, :256], packed_codes)
        torch.testing.assert_close(
            packed[0, 256:], scales.to(torch.float8_e4m3fn).view(torch.uint8)
        )

    def test_write_preserves_other_slots(self):
        values = torch.ones((4, 512), dtype=torch.bfloat16)
        pool = torch.full((3, 4, 1, 528), 71, dtype=torch.uint8)
        layout = Layout.V41_FLASHMLA_SWA_FP8
        write_flashmla_kv(pool, torch.tensor([4, -1, 8, 0]), values, layout)
        rows = pool.view(-1, 528)
        expected = pack_flashmla_kv(values, layout)
        torch.testing.assert_close(rows[4], expected[0])
        torch.testing.assert_close(rows[8], expected[2])
        self.assertTrue((rows[0] == 0).all())
        self.assertTrue((rows[[1, 3, 5, 9]] == 71).all())


class TestFlashMLAIndices(unittest.TestCase):
    def test_decode_maps_slots_and_pads_dead_rows(self):
        indices = torch.tensor([[0, 3, 4, 6, 8], [3, 4, -1, 0, 1], [0, 4, 1, 2, 3]])
        lengths = torch.tensor([4, 3, 2], dtype=torch.int32)
        table = torch.tensor([[3, 5], [4, 0], [9, -1]], dtype=torch.int32)
        physical, valid_lengths = physical_flashmla_indices(
            indices,
            lengths,
            table,
            torch.arange(4, dtype=torch.int32),
            num_queries=4,
            page_size=4,
            num_pages=6,
            decode=True,
        )
        self.assertEqual(physical.shape, (4, 64))
        self.assertEqual(physical.dtype, torch.int32)
        self.assertEqual(
            physical[:, :5].tolist(),
            [
                [12, 15, 20, 22, -1],
                [19, -1, -1, -1, -1],
                [-1] * 5,
                [-1] * 5,
            ],
        )
        self.assertTrue((physical[:, 5:] == -1).all())
        self.assertEqual(valid_lengths.tolist(), [4, 3, 0, 0])

    def test_ragged_and_live_mask(self):
        indices = torch.tensor([[0, 4], [1, 5], [0, 4], [1, 5]], dtype=torch.int32)
        physical, lengths = physical_flashmla_indices(
            indices,
            torch.full((4, 1), 2, dtype=torch.int32),
            torch.tensor([[1, 2], [4, 5], [6, 7]], dtype=torch.int32),
            torch.tensor([0, 2, 2, 4], dtype=torch.int32),
            num_queries=4,
            page_size=4,
            num_pages=8,
            decode=False,
            live_rows=torch.tensor([True, True, True, False]),
        )
        self.assertEqual(physical[:, :2].tolist(), [[4, 8], [5, 9], [24, 28], [-1, -1]])
        self.assertEqual(lengths.tolist(), [2, 2, 2, 0])


class TestFlashMLADispatch(unittest.TestCase):
    def setUp(self):
        self.q = torch.zeros((3, 64, 512), dtype=torch.bfloat16)
        self.k = torch.zeros((2, 4, 1, 528), dtype=torch.uint8)
        self.extra_k = torch.zeros((2, 2, 1, 288), dtype=torch.uint8)
        self.indices = torch.full((3, 64), 4, dtype=torch.int32)
        self.lengths = torch.tensor([1, 0, 0], dtype=torch.int32)
        self.extra_lengths = torch.tensor([0, 1, 0], dtype=torch.int32)
        self.sinks = torch.ones(64, dtype=torch.float32)

    def _call(self, fused=None):
        return flashmla_attention(
            self.q,
            k_cache=self.k,
            indices=self.indices,
            topk_length=self.lengths,
            softmax_scale=512**-0.5,
            sinks=self.sinks,
            extra_k_cache=self.extra_k,
            extra_indices=self.indices,
            extra_topk_length=self.extra_lengths,
            fused=fused,
        )

    def test_fused_dispatch_passes_raw_query_and_quantized_result(self):
        result = (
            torch.empty(3, 8, 4096, dtype=torch.float8_e4m3fn),
            torch.empty(3, 8, 64, dtype=torch.int16),
        )
        fused = Mock(return_value=result)
        params = FlashMLADecodeParams(
            torch.tensor([10, 11, -1]), torch.ones(16, 64), 8, True, 1e-6
        )
        with patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu.operators.attention": SimpleNamespace(
                    fused_flash_mla_decode=fused
                ),
            },
        ):
            self.assertIs(self._call(params), result)
        self.assertIs(fused.call_args.args[0], self.q)
        kwargs = fused.call_args.kwargs
        self.assertIs(kwargs["k_cache"], self.k)
        self.assertIs(kwargs["extra_k_cache"], self.extra_k)
        self.assertIs(kwargs["cos_sin_cache"], params.cos_sin_cache)
        self.assertIs(kwargs["topk_length"], self.lengths)
        self.assertEqual(kwargs["positions"].tolist(), [10, 11, 0])
        self.assertTrue(kwargs["enable_q_norm"])
        self.assertEqual(kwargs["n_wv_group"], 8)

    def test_nonfused_paged_attention_masks_empty_rows(self):
        paged = Mock(return_value=(torch.ones_like(self.q).unsqueeze(1), None))
        with patch.dict(
            sys.modules,
            {
                "flash_mla": SimpleNamespace(flash_mla_with_kvcache=paged),
                "flash_mla.flash_mla_interface": SimpleNamespace(
                    FlashMLASchedMeta=object
                ),
            },
        ):
            output = self._call()
        self.assertTrue((output[:2] == 1).all())
        self.assertTrue((output[2] == 0).all())
        self.assertEqual(paged.call_args.kwargs["q"].shape, (3, 1, 64, 512))
        self.assertEqual(paged.call_args.kwargs["indices"].shape, (3, 1, 64))

    def test_dependency_check_uses_flashmla_package_exports(self):
        with patch.dict(
            sys.modules,
            {
                "flash_mla": SimpleNamespace(
                    flash_mla_with_kvcache=Mock(),
                    fused_norm_rope_attn_rope_cast=SimpleNamespace(decode=Mock()),
                ),
                "flash_mla.flash_mla_interface": SimpleNamespace(
                    FlashMLASchedMeta=object
                ),
                "sgl_kernel_npu.operators.attention": SimpleNamespace(
                    fused_flash_mla_decode=Mock()
                ),
            },
        ):
            require_flashmla()

    def test_mn_major_scales_are_reinterpreted_as_byte_pairs(self):
        packed = torch.arange(24, dtype=torch.int16).reshape(2, 4, 3).permute(2, 0, 1)
        scales = flashmla_wo_a_scales(packed)
        self.assertEqual(scales.shape, (3, 2, 4, 2))
        self.assertEqual(scales.dtype, torch.uint8)
        torch.testing.assert_close(scales[..., 0], packed.to(torch.uint8))
        self.assertTrue((scales[..., 1] == 0).all())

    def test_rope_table_is_shared_and_matches_cos_then_sin(self):
        angles = torch.arange(16, dtype=torch.float32).view(4, 4)
        freqs = torch.polar(torch.ones_like(angles), angles)
        owner = torch.nn.Module()
        rope = Dsv4NpuRoPE.for_freqs(freqs, owner)
        table = rope.flashmla_table()
        torch.testing.assert_close(
            table, torch.cat((angles.cos(), angles.sin()), dim=-1)
        )
        self.assertIs(rope.flashmla_table(allow_build=False), table)
        self.assertFalse(owner.state_dict())


if __name__ == "__main__":
    unittest.main()
