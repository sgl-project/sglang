"""LoRA MoE must not overwrite inputs shared experts read on another stream.

In-place reduction races with that read during decode graph replay. FusedMoE passes
``inplace=True`` explicitly, so changing the config default does not fix it:
the real LoRA wrapper must disable it on the shared runner config object.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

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

    def test_online_weight_updates_follow_the_provider_cache(self):
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.lora.layers import FusedMoEWithLoRA
        from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
        from sglang.srt.lora.moe.runner import MoeLoraRunner
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        for family, vendor, backend, has_cache in (
            ("nvfp4", "cutedsl", MoeRunnerBackend.LORA_CUTEDSL, True),
            ("nvfp4", "cutedsl_w4a16", MoeRunnerBackend.LORA_CUTEDSL, True),
            ("fp8", "marlin", MoeRunnerBackend.LORA_MARLIN, True),
            ("fp8", "cutedsl", MoeRunnerBackend.LORA_CUTEDSL, False),
            ("bf16", "triton", MoeRunnerBackend.LORA_TRITON, False),
        ):
            with self.subTest(family=family, vendor=vendor):
                runner = object.__new__(MoeLoraRunner)
                provider_cls = select_provider_cls("expert_major", family, vendor)
                runner.providers = {"expert_major": object.__new__(provider_cls)}
                base = _make_base_layer()
                base.run_moe_core = mock.Mock()
                with (
                    mock.patch(
                        "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                        return_value=backend,
                    ),
                    mock.patch.object(MoeLoraRunner, "from_layer", return_value=runner),
                    mock.patch(
                        "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                        return_value=False,
                    ),
                ):
                    layer = FusedMoEWithLoRA(
                        base,
                        types.SimpleNamespace(
                            name="triton_v2", lora_workspace=object()
                        ),
                        max_lora_rank=16,
                    )
                    error = _unsupported_derived_weight_cache_error(layer)
                if has_cache:
                    self.assertIn("Online weight updates are not supported", error)
                else:
                    self.assertIsNone(error)


class SM120ContiguousPrePermuteTest(CustomTestCase):
    def test_out_of_place_runner_keeps_hidden_states(self):
        # A deferred shared expert reads hidden_states after the routed experts.
        from sglang.kernels.ops.moe import ep_moe_kernels
        from sglang.kernels.ops.quantization import fp8_kernel
        from sglang.srt.layers.moe.moe_runner.deep_gemm_sm120 import (
            _pre_permute_standard_contig,
        )

        for inplace in (True, False):
            hidden_states = torch.ones(4, 128)
            with (
                self.subTest(inplace=inplace),
                mock.patch.object(ep_moe_kernels, "ep_scatter"),
                mock.patch.object(
                    fp8_kernel,
                    "sglang_per_token_group_quant_fp8",
                    side_effect=lambda x, *_, **__: (x.clone(), None),
                ),
            ):
                _pre_permute_standard_contig(
                    hidden_states,
                    topk_ids=torch.zeros(4, 2, dtype=torch.int32),
                    topk_weights=torch.ones(4, 2),
                    runner_config=MoeRunnerConfig(
                        num_local_experts=2, top_k=2, inplace=inplace
                    ),
                    running_state={},
                )
                self.assertEqual(hidden_states.numel(), 0 if inplace else 4 * 128)


if __name__ == "__main__":
    unittest.main()
