"""Kimi-K3 CPU checks: expert layout metadata, the prefill MoE autotune gate,
and the MoE top-k format."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopKOutputFormat
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models import kimi_k3
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
)
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestKimiK3ExpertPlacement(CustomTestCase):
    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args(
            enable_eplb=False, ep_num_redundant_experts=0
        )
        scope.install()
        self.addCleanup(scope.restore)

    def test_text_and_multimodal_metadata(self):
        config = KimiLinearConfig(
            num_hidden_layers=93, num_experts=896, num_expert_group=1
        )
        with get_exec().moe.override(enable_eplb=False, ep_num_redundant_experts=0):
            text = KimiK3LinearForCausalLM.get_model_config_for_expert_location(config)
            multimodal = (
                KimiK3ForConditionalGeneration.get_model_config_for_expert_location(
                    SimpleNamespace(text_config=config)
                )
            )
        self.assertEqual(text, multimodal)
        self.assertEqual(
            (text.num_layers, text.num_logical_experts, text.num_groups), (93, 896, 1)
        )


Model = KimiK3ForConditionalGeneration


def _situ_moe_layer(*, use_mega_moe: bool) -> FusedMoE:
    method = object.__new__(Mxfp4MoEMethod)
    method.uses_trtllm_situ_routed = lambda: True
    method.use_mega_moe = use_mega_moe
    layer = object.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method
    layer.num_local_experts = 4
    return layer


class _StandIn:
    def __init__(self, *layers: FusedMoE):
        self._layers = layers
        self._situ_routed_moe_layers = Model._find_situ_routed_moe_layers(self)

    def modules(self):
        return iter(self._layers)


class TestKimiK3PrefillMoeAutotune(CustomTestCase):
    """The prefill MoE autotune must tune only on plain PD prefill, and never a layer
    whose weights are not laid out for the trtllm-gen op (startup would fail)."""

    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args()
        scope.install()
        self.addCleanup(scope.restore)

    def test_megamoe_layer_is_never_tuned(self):
        trtllm = _situ_moe_layer(use_mega_moe=False)
        mega = _situ_moe_layer(use_mega_moe=True)
        self.assertEqual(_StandIn(trtllm, mega)._situ_routed_moe_layers, [trtllm])
        with get_disagg().override(disaggregation_mode="prefill"):
            self.assertFalse(Model.wants_prefill_autotune(_StandIn(mega)))

    def test_tunes_only_on_plain_pd_prefill(self):
        model = _StandIn(_situ_moe_layer(use_mega_moe=False))
        skip = ["flashinfer::trtllm_fp4_block_scale_moe"]
        cases = (
            ("pd_prefill", "prefill", False, MoeA2ABackend.NONE, None, True),
            ("decode", "decode", False, MoeA2ABackend.NONE, None, False),
            ("not_disaggregated", "null", False, MoeA2ABackend.NONE, None, False),
            ("dp_attention", "prefill", True, MoeA2ABackend.NONE, None, False),
            ("deepep_a2a", "prefill", False, MoeA2ABackend.DEEPEP, None, False),
            ("op_skipped", "prefill", False, MoeA2ABackend.NONE, skip, False),
        )
        for name, mode, dp_attention, a2a, skip_ops, expected in cases:
            with (
                self.subTest(name),
                get_disagg().override(disaggregation_mode=mode),
                get_flags().dp.override(enabled=dp_attention),
                get_flags().moe.override(a2a_backend=a2a),
                get_exec().kernel.override(flashinfer_autotune_skip_ops=skip_ops),
            ):
                self.assertEqual(Model.wants_prefill_autotune(model), expected)


class _TrtllmRoutedExperts(torch.nn.Module):
    """Routed experts whose NVFP4 method resolved ``auto`` to TRT-LLM at load."""

    runner_backend = MoeRunnerBackend.FLASHINFER_TRTLLM
    routing_method_type = RoutingMethodType.DeepSeekV3
    should_fuse_routed_scaling_factor_in_topk = True

    def __init__(self, **kwargs):
        super().__init__()


class _Gate(torch.nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.e_score_correction_bias = torch.zeros(config.num_experts)


class TestKimiK3MoeTopKFormat(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(ep_num_redundant_experts=0)
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        self.enterContext(get_model().override(shared_experts=SharedExpertsConfig()))

    def test_auto_resolved_to_trtllm_keeps_precomputed_topk(self):
        """Under auto, a SiTU layer whose experts resolve to TRT-LLM passes precomputed
        top-k: TRT-LLM cannot route from the fused front's row-strided logits."""
        config = SimpleNamespace(
            hidden_size=16,
            moe_intermediate_size=32,
            moe_renormalize=True,
            routed_scaling_factor=2.5,
            num_shared_experts=0,
            routed_expert_hidden_size=None,
            num_experts=8,
            num_experts_per_token=2,
            hidden_act="situ",
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            num_expert_group=1,
            topk_group=1,
            moe_router_activation_func="sigmoid",
        )
        with (
            get_parallel().override(tp_size=1, shared_experts_tp_size=None),
            patch.object(kimi_k3, "MoEGate", _Gate),
            patch.object(
                kimi_k3, "get_moe_impl_class", return_value=_TrtllmRoutedExperts
            ),
        ):
            moe = kimi_k3.KimiK3MoE(
                config,
                quant_config=ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    exclude_modules=[],
                ),
            )
        self.assertIs(moe.topk.topk_config.output_format, TopKOutputFormat.STANDARD)


if __name__ == "__main__":
    unittest.main()
