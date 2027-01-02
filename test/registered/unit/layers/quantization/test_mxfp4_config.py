"""Mixed MXFP4 checkpoints must construct FP8 and unquantized linear weights."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMxfp4Config(CustomTestCase):
    def setUp(self):
        # Exercise the shared parser independently of the CI host's backend.
        self.hip_patch = patch.object(mxfp4, "_is_hip", False)
        self.sail_patch = patch.object(mxfp4, "_is_sail", False)
        self.hip_patch.start()
        self.sail_patch.start()
        self.addCleanup(self.hip_patch.stop)
        self.addCleanup(self.sail_patch.stop)

    def test_mixed_linear_weights(self):
        """Checkpoint metadata selects FP8 and BF16 weights for fused linears."""
        for ignore_key in ("ignore", "ignored_layers", "modules_to_not_convert"):
            with self.subTest(ignore_key=ignore_key):
                config = mxfp4.Mxfp4Config.from_config(
                    {
                        "quant_method": "mxfp4",
                        ignore_key: ["model.linear.left", "model.linear.right"],
                        "fp8_channelwise_layers": [
                            "model.attn.left",
                            "model.attn.right",
                        ],
                        "packed_modules_mapping": {"packed": ["left", "right"]},
                    }
                )
                fp8 = ReplicatedLinear(
                    32,
                    64,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=config,
                    prefix="model.attn.packed",
                )
                self.assertIsInstance(fp8.quant_method, W8A8Fp8LinearMethod)
                self.assertEqual(fp8.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(fp8.weight.shape), (64, 32))
                self.assertEqual(tuple(fp8.weight_scale.shape), (64, 1))
                bf16 = ReplicatedLinear(
                    32,
                    64,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=config,
                    prefix="model.linear.packed",
                )
                self.assertIsInstance(bf16.quant_method, UnquantizedLinearMethod)
                self.assertEqual(bf16.weight.dtype, torch.bfloat16)
                self.assertEqual(tuple(bf16.weight.shape), (64, 32))

    def test_inconsistent_fused_precision_rejected(self):
        """A fused linear cannot silently mix FP8 and non-FP8 shards."""
        config = mxfp4.Mxfp4Config.from_config(
            {
                "quant_method": "mxfp4",
                "fp8_channelwise_layers": ["model.attn.left"],
                "packed_modules_mapping": {"packed": ["left", "right"]},
            }
        )
        with self.assertRaisesRegex(ValueError, "some but not all shards"):
            ReplicatedLinear(
                32, 64, bias=False, quant_config=config, prefix="model.attn.packed"
            )

    def test_unlisted_linear_remains_unsupported(self):
        """Missing or empty mixed metadata must not enable dense MXFP4 linears."""
        for metadata in (
            {},
            {
                "ignore": [],
                "fp8_channelwise_layers": [],
                "packed_modules_mapping": {},
            },
        ):
            with self.subTest(metadata=metadata):
                config = mxfp4.Mxfp4Config.from_config(
                    {"quant_method": "mxfp4", **metadata}
                )
                with self.assertRaises(NotImplementedError):
                    ReplicatedLinear(
                        32, 64, bias=False, quant_config=config, prefix="model.linear"
                    )


if __name__ == "__main__":
    unittest.main()
