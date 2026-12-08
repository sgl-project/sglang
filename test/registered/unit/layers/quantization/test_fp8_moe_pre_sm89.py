"""FP8 MoE must fail at load time on GPUs without native FP8 tensor cores.

Dense FP8 keeps working on pre-Ada GPUs through the weight-only Marlin
fallback, and FP4 experts can use Humming's W4A16 path. The remaining runners
have no supported pre-Ada FP8 path, so ``Fp8MoEMethod`` rejects those devices
with a pointer instead of letting the Triton FP8 kernels fail later at
CUDA-graph capture. Everything is mocked, so this runs on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.test.test_utils import CustomTestCase


def _block_fp8_config() -> Fp8Config:
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


def _plain_backend() -> MoeRunnerBackend:
    return MoeRunnerBackend.AUTO


class TestFp8MoEPreSm89Guard(CustomTestCase):
    def test_rejects_pre_ada_cuda_device(self):
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(fp8, "get_device_capability", return_value=(8, 0)),
            patch.object(fp8, "get_cuda_version", return_value=(12, 4)),
            patch.object(fp8, "get_moe_runner_backend", return_value=_plain_backend()),
        ):
            with self.assertRaises(ValueError) as ctx:
                Fp8MoEMethod(_block_fp8_config())

        message = str(ctx.exception)
        self.assertIn("SM89 with CUDA 12.4+", message)
        self.assertIn("SM80 with CUDA 12.4", message)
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

    def test_rejects_lora_marlin_without_native_fp8(self):
        # MoeLoraRunner.from_layer requires SM90/SM100. Exempting lora_marlin
        # here would only defer the failure until runner construction.
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(
                fp8,
                "get_device_capability",
                return_value=(8, 0),
            ),
            patch.object(fp8, "get_cuda_version", return_value=(12, 4)),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.LORA_MARLIN,
            ),
            self.assertRaises(ValueError),
        ):
            Fp8MoEMethod(_block_fp8_config())

    def test_rejects_marlin_w4a16_fp4_experts(self):
        # Mxfp4MarlinMoEMethod.process_weights_after_loading requires SM90 or
        # SM120 (or SM90/SM100/SM120 for lora_marlin), so it is not a pre-Ada
        # escape hatch either.
        config = Fp8Config(is_checkpoint_fp8_serialized=True, is_fp4_experts=True)
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(fp8, "get_device_capability", return_value=(8, 0)),
            patch.object(fp8, "get_cuda_version", return_value=(12, 4)),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.MARLIN,
            ),
            self.assertRaises(ValueError),
        ):
            Fp8MoEMethod(config)

    def test_accepts_humming_w4a16_fp4_experts(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=True, is_fp4_experts=True)
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.HUMMING,
            ),
        ):
            Fp8MoEMethod(config)

    def test_humming_does_not_exempt_non_fp4_experts(self):
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(fp8, "get_device_capability", return_value=(8, 0)),
            patch.object(fp8, "get_cuda_version", return_value=(12, 4)),
            patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.HUMMING,
            ),
            self.assertRaises(ValueError),
        ):
            Fp8MoEMethod(_block_fp8_config())

    def test_error_reports_cuda_tooling_not_only_capability(self):
        # SM89 with an older CUDA toolkit also makes cutlass_fp8_supported()
        # false; naming only the device would give a contradictory diagnosis.
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "cutlass_fp8_supported", return_value=False),
            patch.object(fp8, "get_device_capability", return_value=(8, 9)),
            patch.object(fp8, "get_cuda_version", return_value=(12, 1)),
            patch.object(fp8, "get_moe_runner_backend", return_value=_plain_backend()),
        ):
            with self.assertRaises(ValueError) as ctx:
                Fp8MoEMethod(_block_fp8_config())

        message = str(ctx.exception)
        self.assertIn("SM89 with CUDA 12.4+", message)
        self.assertIn("SM89 with CUDA 12.1", message)


if __name__ == "__main__":
    unittest.main(verbosity=3)
