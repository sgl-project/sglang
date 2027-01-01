import unittest
from unittest.mock import patch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFp8Config(CustomTestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "sglang.srt.layers.quantization.fp8.envs.SGLANG_FP8_IGNORED_LAYERS.get",
                return_value=None,
            )
        )

    def test_invalid_block_dimensions(self):
        for block_size in (
            [0, 128],
            [128, 0],
            [-1, 128],
            [128, -1],
            [True, 128],
            [128, False],
            [128.0, 128],
            [128, "128"],
            [None, 128],
        ):
            with self.subTest(block_size=block_size):
                with self.assertRaisesRegex(ValueError, "weight_block_size"):
                    Fp8Config.from_config(
                        {
                            "quant_method": "fp8",
                            "activation_scheme": "dynamic",
                            "weight_block_size": block_size,
                        }
                    )

    def test_invalid_block_container(self):
        for block_size in (128, True, "12", {"n": 128, "k": 128}):
            with self.subTest(block_size=block_size):
                with self.assertRaisesRegex(ValueError, "weight_block_size"):
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        weight_block_size=block_size,
                    )

    def test_valid_block_sizes_are_preserved(self):
        # Validate the metadata, without imposing a backend-specific tile size.
        for block_size in ([128, 128], [32, 32], [1, 32], (128, 128)):
            with self.subTest(block_size=block_size):
                config = Fp8Config.from_config(
                    {
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                        "weight_block_size": block_size,
                    }
                )
                self.assertEqual(config.weight_block_size, block_size)

    def test_per_tensor_config_has_no_block_size(self):
        self.assertIsNone(Fp8Config().weight_block_size)

    def test_existing_block_constraints(self):
        with self.assertRaisesRegex(ValueError, "fp8-serialized"):
            Fp8Config(weight_block_size=[128, 128])
        with self.assertRaisesRegex(ValueError, "2 dimensions"):
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128])
        with self.assertRaisesRegex(ValueError, "dynamic activation"):
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="static",
                weight_block_size=[128, 128],
            )

    def test_mxfp8_default_block_size(self):
        config = Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        self.assertEqual(config.weight_block_size, [1, 32])


if __name__ == "__main__":
    unittest.main()
