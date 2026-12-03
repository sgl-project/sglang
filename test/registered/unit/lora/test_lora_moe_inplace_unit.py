"""LoRA MoE must not overwrite inputs shared experts read on another stream.

In-place reduction races with that read during decode graph replay. FusedMoE passes
``inplace=True`` explicitly, so changing the config default does not fix it:
the real LoRA wrapper must disable it on the shared runner config object.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types
import unittest
import unittest.mock as mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.test.test_utils import CustomTestCase


def _make_base_layer() -> types.SimpleNamespace:
    """The attribute surface FusedMoEWithLoRA.__init__ reads off its base FusedMoE."""
    config = MoeRunnerConfig(
        num_experts=8,
        num_local_experts=8,
        hidden_size=64,
        intermediate_size_per_partition=32,
        layer_id=0,
        top_k=2,
        num_fused_shared_experts=0,
        params_dtype=torch.bfloat16,
        activation="silu",
        inplace=True,
    )
    # Let AUTO use Triton; quant-info getters remain mocked.
    quant_method = mock.MagicMock()
    quant_method.runner = None
    return types.SimpleNamespace(
        quant_method=quant_method,
        moe_runner_config=config,
        dispatcher=None,
        num_local_experts=8,
        should_fuse_routed_scaling_factor_in_topk=False,
        moe_tp_size=1,
        moe_tp_rank=0,
        intermediate_size_per_partition=32,
        runner=None,
    )


class FusedMoEWithLoRAInplaceTest(CustomTestCase):
    def test_constructor_forces_inplace_off(self):
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        base_layer = _make_base_layer()
        lora_backend = types.SimpleNamespace(name="triton")
        self.assertTrue(base_layer.moe_runner_config.inplace)
        layer = FusedMoEWithLoRA(base_layer, lora_backend)
        self.assertIs(layer.moe_runner_config, base_layer.moe_runner_config)
        self.assertFalse(layer.moe_runner_config.inplace)

    def test_marlin_hook_runners_refuse_padded_gated_layers(self):
        """The marlin and experimental_sgl_marlin LoRA runners add the up delta at
        the unpadded offset, so wrapping a gated layer whose halves Marlin prep
        padded (96 to 128) stops at startup instead of serving wrong outputs."""
        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        base_layer = _make_base_layer()
        base_layer.intermediate_size_per_partition = 96
        base_layer.quant_method = mock.create_autospec(
            ModelOptNvFp4FusedMoEMethod, instance=True
        )
        # Marlin packs w2 as [experts, padded intermediate / 16, ...].
        base_layer.quant_method.get_marlin_quant_info.return_value = (
            types.SimpleNamespace(w2_qweight=torch.empty(8, 128 // 16, 4))
        )
        for backend in (
            MoeRunnerBackend.MARLIN,
            MoeRunnerBackend.EXPERIMENTAL_SGL_MARLIN,
        ):
            with (
                self.subTest(backend=backend.value),
                mock.patch(
                    "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                    return_value=backend,
                ),
                mock.patch("sglang.srt.layers.moe.moe_runner.runner.MoeRunner"),
            ):
                with self.assertRaisesRegex(ValueError, "padded from .* of 96"):
                    FusedMoEWithLoRA(base_layer, types.SimpleNamespace(name="triton"))


if __name__ == "__main__":
    unittest.main()
