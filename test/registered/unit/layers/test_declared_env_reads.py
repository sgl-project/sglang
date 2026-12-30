"""Declared boolean switches accept yes/y when read through `envs`."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.test.test_utils import CustomTestCase


class TestDeclaredEnvReads(CustomTestCase):
    def test_yes_forces_fp8_marlin(self):
        with (
            envs.SGLANG_FORCE_FP8_MARLIN.override("yes"),
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "can_auto_enable_marlin_fp8", return_value=False),
        ):
            method = Fp8LinearMethod(Fp8Config(is_checkpoint_fp8_serialized=True))
        self.assertTrue(method.use_marlin)


if __name__ == "__main__":
    unittest.main()
