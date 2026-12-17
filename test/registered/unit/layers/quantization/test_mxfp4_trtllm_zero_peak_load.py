"""MXFP4 TRT-LLM MoE allocates native E8M0 scales and shuffles weights in place.

python -m pytest test/registered/unit/layers/quantization/test_mxfp4_trtllm_zero_peak_load.py -v
"""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe.mega_moe import _mega_moe_sf_as_fp32
from sglang.srt.layers.quantization import mxfp4_flashinfer_trtllm_moe as mxfp4
from sglang.srt.layers.quantization.utils import reorder_w1w3_to_w3w1
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _fake_perm(cache, tensor_2d, epilogue_tile_m, num_elts_per_sf=None):
    rows = tensor_2d.shape[0]
    return torch.arange(rows - 1, -1, -1, dtype=torch.long)


def _fake_interleave(scale_2d):
    return scale_2d.flip(-1).contiguous()


def _make_layer(scale_dtype):
    torch.manual_seed(0)
    experts, inter, hidden = 4, 128, 128
    layer = torch.nn.Module()
    w13 = torch.randint(-128, 128, (experts, 2 * inter, hidden // 2), dtype=torch.int8)
    w2 = torch.randint(-128, 128, (experts, hidden, inter // 2), dtype=torch.int8)
    s13 = (
        torch.randint(-4, 4, (experts, 2 * inter, hidden // 32))
        .float()
        .exp2()
        .to(scale_dtype)
    )
    s2 = (
        torch.randint(-4, 4, (experts, hidden, inter // 32))
        .float()
        .exp2()
        .to(scale_dtype)
    )
    for name, t in (
        ("w13_weight", w13),
        ("w2_weight", w2),
        ("w13_weight_scale_inv", s13),
        ("w2_weight_scale_inv", s2),
    ):
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    layer.num_experts = experts
    layer.num_local_experts = experts
    return layer


class TestMxfp4TrtllmZeroPeakLoad(CustomTestCase):
    def test_create_weights_uses_native_e8m0_scales_and_mega_moe_widens(self):
        layer = torch.nn.Module()
        method = object.__new__(mxfp4.Mxfp4FlashinferTrtllmMoEMethod)
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=128,
            intermediate_size_per_partition=128,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.float8_e8m0fnu)
        self.assertEqual(layer.w2_weight_scale_inv.dtype, torch.float8_e8m0fnu)
        self.assertTrue(
            torch.equal(
                _mega_moe_sf_as_fp32(layer.w13_weight_scale_inv.data),
                torch.ones_like(layer.w13_weight_scale_inv.data, dtype=torch.float32),
            )
        )

    def test_official_shuffle_is_bit_identical_and_in_place(self):
        for scale_dtype in (torch.float8_e8m0fnu, torch.float32):
            with self.subTest(scale_dtype=scale_dtype):
                layer = _make_layer(scale_dtype)
                orig_w13_ptr = layer.w13_weight.data.data_ptr()
                orig_w2_ptr = layer.w2_weight.data.data_ptr()

                # Compute reference with out-of-place reorder_w1w3_to_w3w1 + permute.
                ref_w13, ref_s13 = reorder_w1w3_to_w3w1(
                    layer.w13_weight.data.clone(),
                    layer.w13_weight_scale_inv.data.clone().to(torch.float8_e8m0fnu),
                )
                ref_w2 = layer.w2_weight.data.clone()
                ref_s2 = layer.w2_weight_scale_inv.data.clone().to(torch.float8_e8m0fnu)
                ref_g1_w = torch.stack(
                    [
                        ref_w13[i].view(torch.uint8)[_fake_perm({}, ref_w13[i], 128)]
                        for i in range(4)
                    ]
                )
                ref_g2_w = torch.stack(
                    [
                        ref_w2[i].view(torch.uint8)[_fake_perm({}, ref_w2[i], 128)]
                        for i in range(4)
                    ]
                )
                ref_g1_s = (
                    torch.stack(
                        [
                            _fake_interleave(
                                ref_s13[i].view(torch.uint8)[
                                    _fake_perm({}, ref_s13[i], 128)
                                ]
                            )
                            for i in range(4)
                        ]
                    )
                    .view(torch.float8_e4m3fn)
                    .reshape(4, ref_w13.shape[1], -1)
                )
                ref_g2_s = (
                    torch.stack(
                        [
                            _fake_interleave(
                                ref_s2[i].view(torch.uint8)[
                                    _fake_perm({}, ref_s2[i], 128)
                                ]
                            )
                            for i in range(4)
                        ]
                    )
                    .view(torch.float8_e4m3fn)
                    .reshape(4, ref_w2.shape[1], -1)
                )

                method = object.__new__(mxfp4.Mxfp4FlashinferTrtllmMoEMethod)
                method._fp8 = Mock()
                method.prefix = "test.experts"
                method.flashinfer_mxfp4_moe_precision = "default"
                with (
                    patch.object(mxfp4, "_USE_OFFICIAL_SHUFFLE", True),
                    patch.object(
                        mxfp4,
                        "_maybe_get_cached_w3_w1_permute_indices",
                        _fake_perm,
                        create=True,
                    ),
                    patch.object(
                        mxfp4,
                        "get_w2_permute_indices_with_cache",
                        _fake_perm,
                        create=True,
                    ),
                    patch.object(
                        mxfp4, "block_scale_interleave", _fake_interleave, create=True
                    ),
                    patch(
                        "sglang.srt.layers.moe.moe_runner.flashinfer_trtllm.cuda_mxfp4_decode_moe_supported",
                        return_value=False,
                    ),
                ):
                    method.process_weights_after_loading(layer)

                self.assertEqual(layer.w13_weight.data.data_ptr(), orig_w13_ptr)
                self.assertEqual(layer.w2_weight.data.data_ptr(), orig_w2_ptr)
                self.assertTrue(torch.equal(layer.w13_weight.data, ref_g1_w))
                self.assertTrue(torch.equal(layer.w2_weight.data, ref_g2_w))
                self.assertTrue(
                    torch.equal(
                        layer.w13_weight_scale_inv.data.view(torch.uint8),
                        ref_g1_s.view(torch.uint8),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        layer.w2_weight_scale_inv.data.view(torch.uint8),
                        ref_g2_s.view(torch.uint8),
                    )
                )

    def test_pad_intermediate_size_and_empty_experts_and_noncontiguous(self):
        # 1. _pad_intermediate_size fills E8M0 scale tails with 1.0 (byte 127).
        layer = _make_layer(torch.float8_e8m0fnu)
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight.data[:, :128, :].contiguous(), requires_grad=False
        )
        layer.w13_weight_scale_inv = torch.nn.Parameter(
            layer.w13_weight_scale_inv.data[:, :128, :].contiguous(),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_weight.data[:, :, :32].contiguous(), requires_grad=False
        )
        layer.w2_weight_scale_inv = torch.nn.Parameter(
            layer.w2_weight_scale_inv.data[:, :, :2].contiguous(), requires_grad=False
        )
        mxfp4._pad_intermediate_size(layer)
        self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.float8_e8m0fnu)
        self.assertTrue(
            torch.all(
                layer.w13_weight_scale_inv.data[:, 64:128].view(torch.uint8) == 127
            )
        )
        self.assertTrue(
            torch.all(layer.w2_weight_scale_inv.data[:, :, 2:].view(torch.uint8) == 127)
        )

        # 2. num_experts == 0 returns cleanly without IndexError.
        empty = torch.nn.Module()
        method = object.__new__(mxfp4.Mxfp4FlashinferTrtllmMoEMethod)
        method._fp8 = Mock()
        method.prefix = "test.empty"
        method.flashinfer_mxfp4_moe_precision = "default"
        method.create_weights(
            empty,
            num_experts=0,
            hidden_size=128,
            intermediate_size_per_partition=128,
            params_dtype=torch.bfloat16,
        )
        empty.num_local_experts = 0
        method.process_weights_after_loading(empty)
        self.assertEqual(empty.w13_weight.dtype, torch.uint8)
        self.assertEqual(empty.w13_weight_scale_inv.dtype, torch.float8_e4m3fn)

        # 3. Non-contiguous strided inputs become contiguous outputs.
        nc = _make_layer(torch.float8_e8m0fnu)
        nc.w13_weight = torch.nn.Parameter(
            nc.w13_weight.data.transpose(1, 2).contiguous().transpose(1, 2),
            requires_grad=False,
        )
        self.assertFalse(nc.w13_weight.is_contiguous())
        with (
            patch.object(mxfp4, "_USE_OFFICIAL_SHUFFLE", True),
            patch.object(
                mxfp4,
                "_maybe_get_cached_w3_w1_permute_indices",
                _fake_perm,
                create=True,
            ),
            patch.object(
                mxfp4, "get_w2_permute_indices_with_cache", _fake_perm, create=True
            ),
            patch.object(
                mxfp4, "block_scale_interleave", _fake_interleave, create=True
            ),
            patch(
                "sglang.srt.layers.moe.moe_runner.flashinfer_trtllm.cuda_mxfp4_decode_moe_supported",
                return_value=False,
            ),
        ):
            method.process_weights_after_loading(nc)
        self.assertTrue(nc.w13_weight.is_contiguous())

    def test_flashinfer_megamoe_views_e8m0_scales_as_uint8(self):
        import sys
        from types import ModuleType, SimpleNamespace

        from sglang.srt.layers.moe import flashinfer_megamoe

        captured = {}

        def _fake_preprocess(weights, intermediate_size, hidden_size):
            captured["w13_dtype"] = weights.w13_scale.dtype
            captured["w2_dtype"] = weights.w2_scale.dtype
            return SimpleNamespace(
                w1_fp4=weights.w13,
                w2_fp4=weights.w2,
                w1_sfb=weights.w13_scale,
                w2_sfb=weights.w2_scale,
            )

        fake_moe_ep = ModuleType("flashinfer.moe_ep")
        fake_moe_ep.MoEWeightPack = lambda **kw: SimpleNamespace(**kw)
        fake_moe_ep.preprocess_mega_weights = _fake_preprocess
        fake_fi = ModuleType("flashinfer")
        fake_fi.moe_ep = fake_moe_ep

        layer = _make_layer(torch.float8_e8m0fnu)
        layer._mega_moe_w4a4 = False
        layer.moe_runner_config = SimpleNamespace(is_gated=True, activation="silu")
        layer.intermediate_size_per_partition = 128
        layer.hidden_size = 128
        with (
            patch.dict(
                sys.modules, {"flashinfer": fake_fi, "flashinfer.moe_ep": fake_moe_ep}
            ),
            patch.object(flashinfer_megamoe, "_init_flashinfer_megamoe_layer_state"),
            patch.object(flashinfer_megamoe, "_uses_sm120_cake", return_value=False),
            patch.object(flashinfer_megamoe, "_bind_transformed_weights"),
        ):
            flashinfer_megamoe.prepare_fp4_moe_weights_for_flashinfer_megamoe(layer)
        self.assertEqual(captured["w13_dtype"], torch.uint8)
        self.assertEqual(captured["w2_dtype"], torch.uint8)


if __name__ == "__main__":
    unittest.main()
