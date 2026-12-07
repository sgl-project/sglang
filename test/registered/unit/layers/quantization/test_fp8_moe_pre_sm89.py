"""FP8 MoE must fail at load time on GPUs without native FP8 tensor cores.

Dense FP8 keeps working on pre-Ada GPUs through the weight-only Marlin
fallback, and the Marlin MoE runners keep the experts in Marlin tiles as well.
The remaining runners have no such fallback, so ``Fp8MoEMethod`` rejects those
devices with a pointer instead of letting the Triton FP8 kernels fail later at
CUDA-graph capture. Everything is mocked, so this runs on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from unittest import mock
from unittest.mock import patch

from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.test.test_utils import CustomTestCase


def _block_fp8_config() -> Fp8Config:
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


def _runner_backend(*, lora_marlin: bool, marlin: bool) -> mock.MagicMock:
    backend = mock.MagicMock()
    backend.is_lora_marlin.return_value = lora_marlin
    backend.is_marlin.return_value = marlin
    backend.is_cutlass.return_value = False
    return backend


def _plain_backend() -> mock.MagicMock:
    return _runner_backend(lora_marlin=False, marlin=False)


class TestFp8MoEPreSm89Guard(CustomTestCase):
    def test_rejects_pre_ada_cuda_device(self):
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(fp8, "get_device_capability", return_value=(8, 0)),
            patch.object(fp8, "get_moe_runner_backend", return_value=_plain_backend()),
        ):
            with self.assertRaises(ValueError) as ctx:
                Fp8MoEMethod(_block_fp8_config())

        message = str(ctx.exception)
        self.assertIn("SM89", message)
        self.assertIn("SM80", message)
        self.assertIn("BF16", message)

    def test_accepts_cuda_device_with_native_fp8(self):
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=True),
            patch.object(fp8, "get_moe_runner_backend", return_value=_plain_backend()),
        ):
            Fp8MoEMethod(_block_fp8_config())

    def test_leaves_non_cuda_devices_alone(self):
        with (
            patch.object(fp8, "_is_cuda", False),
            patch.object(fp8, "get_moe_runner_backend", return_value=_plain_backend()),
        ):
            Fp8MoEMethod(_block_fp8_config())

    def test_accepts_marlin_w8a16_lora_experts(self):
        # lora_marlin keeps the experts in Marlin tiles (W8A16), so a pre-Ada
        # GPU does not need native FP8 tensor cores for it.
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=_runner_backend(lora_marlin=True, marlin=False),
            ),
        ):
            method = Fp8MoEMethod(_block_fp8_config())

        self.assertTrue(method.use_marlin)

    def test_accepts_marlin_w4a16_fp4_experts(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=True, is_fp4_experts=True)
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=_runner_backend(lora_marlin=False, marlin=True),
            ),
        ):
            Fp8MoEMethod(config)


if __name__ == "__main__":
    unittest.main(verbosity=3)
