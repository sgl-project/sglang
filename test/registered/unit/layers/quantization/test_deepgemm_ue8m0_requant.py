"""CPU guards for DeepGEMM UE8M0 weight-scale requantization decisions."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.fp8_utils as fp8_utils
import sglang.srt.model_loader.utils as model_loader_utils
from sglang.srt.layers import deep_gemm_wrapper
from sglang.test.test_utils import CustomTestCase

BLOCK_SIZE = [128, 128]


def _make_params(n: int = 64, k: int = 128):
    weight = torch.nn.Parameter(torch.zeros((n, k)), requires_grad=False)
    weight_scale = torch.nn.Parameter(torch.ones((1, 1)), requires_grad=False)
    weight_scale.format_ue8m0 = False
    return weight, weight_scale


def _requant(
    weight,
    weight_scale,
    block_size,
    *,
    use_deepgemm_runner=True,
    output_dtype=torch.bfloat16,
    **options,
):
    return fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
        weight,
        weight_scale,
        block_size,
        use_deepgemm_runner=use_deepgemm_runner,
        output_dtype=output_dtype,
        weight_shape=weight.shape,
        **options,
    )


class TestDeepGemmUE8M0Requant(CustomTestCase):
    def _enabled_deepgemm_ue8m0(self):
        return patch.multiple(
            deep_gemm_wrapper,
            ENABLE_JIT_DEEPGEMM=True,
            DEEPGEMM_SCALE_UE8M0=True,
        )

    def test_helper_requants_supported_deepgemm_bf16_once(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = _requant(weight, weight_scale, BLOCK_SIZE)
            fired_again = _requant(weight, weight_scale, BLOCK_SIZE)

        self.assertTrue(fired)
        self.assertFalse(fired_again)
        self.assertTrue(weight_scale.format_ue8m0)
        requant.assert_called_once_with(weight, weight_scale, BLOCK_SIZE)

    def test_sm120_requants_grouped_moe_but_not_dense_weights(self):
        """SM120's DeepGEMM grouped MoE GEMM faults on FP32 block scales that are
        not powers of two; dense block-FP8 GEMMs there keep FP32 scales."""
        dense = _make_params()
        experts = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(model_loader_utils, "get_device_sm", return_value=120),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            dense_fired = _requant(*dense, BLOCK_SIZE)
            experts_fired = _requant(*experts, BLOCK_SIZE, grouped_moe=True)

        self.assertFalse(dense_fired)
        self.assertTrue(experts_fired)
        requant.assert_called_once_with(*experts, BLOCK_SIZE)

    def test_helper_skips_non_bf16_output(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = _requant(
                weight, weight_scale, BLOCK_SIZE, output_dtype=torch.float16
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_shape_deepgemm_will_not_run(self):
        weight, weight_scale = _make_params(n=96, k=128)

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = _requant(weight, weight_scale, BLOCK_SIZE)

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_non_deepgemm_runner(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = _requant(
                weight, weight_scale, BLOCK_SIZE, use_deepgemm_runner=False
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_unsupported_block_size(self):
        weight, weight_scale = _make_params()
        unsupported_block_size = [128, 256]

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = _requant(weight, weight_scale, unsupported_block_size)

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()


class TestUe8m0ToFp32(CustomTestCase):
    def test_ue8m0_endpoints_and_dequant(self):
        """UE8M0 byte 0 must decode to 2**-127 and byte 255 to NaN, matching OCP MX v1.0."""
        from sglang.srt.layers.quantization.mxfp8_block_convert import (
            _ue8m0_to_fp32,
            convert_mxfp8_weight_to_block_fp8,
            dequant_mxfp8_2d_to_bf16,
        )

        codes = torch.tensor([0, 1, 127, 254, 255], dtype=torch.uint8)
        decoded = _ue8m0_to_fp32(codes)
        self.assertEqual(decoded[0].view(torch.int32).item(), 0x00400000)
        self.assertEqual(decoded[1].item(), 2.0**-126)
        self.assertEqual(decoded[2].item(), 1.0)
        self.assertEqual(decoded[3].item(), 2.0**127)
        self.assertTrue(torch.isnan(decoded[4]).item())

        non_contig = torch.arange(256, dtype=torch.uint8).reshape(16, 16).t()
        self.assertFalse(non_contig.is_contiguous())
        actual_nc = _ue8m0_to_fp32(non_contig)
        self.assertEqual(actual_nc.shape, non_contig.shape)
        self.assertEqual(actual_nc[0, 0].view(torch.int32).item(), 0x00400000)
        self.assertTrue(torch.isnan(actual_nc[15, 15]).item())
        self.assertEqual(actual_nc[15, 7].item(), 1.0)

        weight = torch.full((2, 32), 16.0, dtype=torch.float8_e4m3fn)
        scales = torch.tensor([[0], [255]], dtype=torch.uint8)
        deq = dequant_mxfp8_2d_to_bf16(weight, scales)
        self.assertEqual(
            deq[0, 0].item(),
            torch.tensor(16.0 * (2.0**-127), dtype=torch.bfloat16).item(),
        )
        self.assertTrue(torch.isnan(deq[1, 0]).item())

        _, block_scale = convert_mxfp8_weight_to_block_fp8(weight, scales, block=128)
        self.assertTrue(torch.isnan(block_scale[0, 0]).item())


if __name__ == "__main__":
    unittest.main(verbosity=3)
