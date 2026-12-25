"""--moe-runner-backend gluon is rejected at startup for layers it cannot serve."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _layer(*, gpt_oss):
    return SimpleNamespace(
        with_bias=gpt_oss,
        moe_runner_config=SimpleNamespace(
            is_gated=True,
            gemm1_alpha=1.702 if gpt_oss else None,
            gemm1_clamp_limit=7.0 if gpt_oss else None,
            gate_up_interleaved=gpt_oss,
            apply_router_weight_on_input=False,
        ),
    )


class TestGluonMoeValidation(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # Both quant methods read the configured MoE runner when constructed.
        publish(
            ServerArgs(model_path="dummy", device="cpu"),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )

    def _validate(self, layer, quant_method):
        with patch.object(
            moe_layer,
            "get_moe_runner_backend",
            return_value=SimpleNamespace(is_gluon=lambda: True),
        ):
            moe_layer._validate_gluon_quant_method(layer, quant_method)

    def test_non_gpt_oss_fp8_model_fails_at_startup(self):
        """A per-tensor FP8 model that is not GPT-OSS used to pass this check and
        crash after the full weight load; it must raise a clear error up front."""
        with self.assertRaisesRegex(ValueError, "only for GPT-OSS") as raised:
            self._validate(_layer(gpt_oss=False), Fp8MoEMethod(Fp8Config()))
        self.assertIn("expert biases", str(raised.exception))

    def test_bf16_gpt_oss_is_told_it_needs_fp8(self):
        with self.assertRaisesRegex(ValueError, "per-tensor FP8"):
            self._validate(_layer(gpt_oss=True), UnquantizedFusedMoEMethod())

    def test_gpt_oss_fp8_is_accepted(self):
        self._validate(_layer(gpt_oss=True), Fp8MoEMethod(Fp8Config()))


if __name__ == "__main__":
    unittest.main()
