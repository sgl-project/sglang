"""Unit tests for QuarkW4A16Int4 weight_scale loading — CPU-only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.parameter import copy_with_check
from sglang.srt.layers.quantization.quark.schemes import quark_w4a16_int4
from sglang.srt.layers.quantization.quark.schemes.quark_w4a16_int4 import (
    QuarkW4A16Int4,
)
from sglang.test.test_utils import CustomTestCase


def _create_layer(params_dtype):
    scheme = QuarkW4A16Int4(
        weight_config={"group_size": 128, "symmetric": True},
        input_config=None,
    )
    layer = torch.nn.Module()
    received = []

    def weight_loader(param, loaded_weight, *args, **kwargs):
        received.append(loaded_weight)
        # Mirror the runtime loader, which rejects downcasts via copy_with_check.
        copy_with_check(param, loaded_weight)

    scheme.create_weights(
        layer,
        output_partition_sizes=[256],
        input_size_per_partition=256,
        params_dtype=params_dtype,
        weight_loader=weight_loader,
    )
    return layer, received


class TestQuarkW4A16Int4ScaleLoader(CustomTestCase):
    """Quark's GPTQ export writes weight_scale in FP32 while the runtime scale
    parameter uses params_dtype (bf16/fp16). Loading must downcast the scale to
    the parameter dtype instead of failing in copy_with_check."""

    def setUp(self):
        patcher = patch.object(
            quark_w4a16_int4, "use_gfx115_kernels", return_value=False
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fp32_scale_is_cast_to_bf16_param_dtype(self):
        layer, received = _create_layer(torch.bfloat16)
        fp32_scale = torch.randn(2, 256, dtype=torch.float32)

        layer.weight_scale.weight_loader(layer.weight_scale, fp32_scale)

        self.assertEqual(layer.weight_scale.dtype, torch.bfloat16)
        self.assertEqual(received[-1].dtype, torch.bfloat16)
        torch.testing.assert_close(
            layer.weight_scale.data, fp32_scale.to(torch.bfloat16)
        )

    def test_bf16_scale_is_loaded_unchanged(self):
        layer, received = _create_layer(torch.bfloat16)
        bf16_scale = torch.randn(2, 256, dtype=torch.bfloat16)

        layer.weight_scale.weight_loader(layer.weight_scale, bf16_scale)

        self.assertEqual(received[-1].dtype, torch.bfloat16)
        torch.testing.assert_close(layer.weight_scale.data, bf16_scale)

    def test_fp32_param_dtype_keeps_fp32_scale(self):
        layer, received = _create_layer(torch.float32)
        fp32_scale = torch.randn(2, 256, dtype=torch.float32)

        layer.weight_scale.weight_loader(layer.weight_scale, fp32_scale)

        self.assertEqual(received[-1].dtype, torch.float32)
        torch.testing.assert_close(layer.weight_scale.data, fp32_scale)


if __name__ == "__main__":
    unittest.main()
