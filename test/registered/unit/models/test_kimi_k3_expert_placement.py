"""Kimi-K3 CPU checks: expert layout metadata and the prefill MoE autotune gate."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
)
from sglang.srt.runtime_context import get_context, get_disagg, get_exec, get_flags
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


if __name__ == "__main__":
    unittest.main()
