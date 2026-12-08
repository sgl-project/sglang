"""What a Bailing MoE V3 layer builds for its shared expert.

The fused MoE applies one SwiGLU clamp to routed and shared experts alike, so a
layer whose routed and shared limits differ keeps its shared expert standalone
even when the model fuses. Each case resolves the model's layout from its entry
class, builds layers under it, and checks what each layer fuses and what its
router emits.
"""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.layers.moe.utils import (
    initialize_moe_config,
    resolve_shared_experts_config,
)
from sglang.srt.models import bailing_moe_v3
from sglang.srt.models.bailing_moe_nextn import BailingMoeForCausalLMNextN
from sglang.srt.models.bailing_moe_v3 import BailingMoE, BailingMoeV3ForCausalLM
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_TOP_K = 2
_NUM_EXPERTS = 4
_NUM_HIDDEN_LAYERS = 3
# Index 0 is a dense layer; 1 matches, 2 differs; 3 is the MTP layer's entry
# (after the target's decoder layers) and differs.
_ROUTED_LIMITS = [0, 7.0, 7.0, 7.0]
_SHARED_LIMITS = [0, 7.0, 10.0, 9.0]


def _config(architecture="BailingMoeV3ForCausalLM"):
    return BailingHybridConfig(
        architectures=[architecture],
        hidden_size=16,
        num_hidden_layers=_NUM_HIDDEN_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=_NUM_EXPERTS,
        num_shared_experts=1,
        num_experts_per_tok=_TOP_K,
        n_group=0,
        topk_group=0,
        moe_intermediate_size=8,
        first_k_dense_replace=1,
        short_conv_kernel_size=4,
        expert_swiglu_limit_list=_ROUTED_LIMITS,
        share_expert_swiglu_limit_list=_SHARED_LIMITS,
    )


class TestBailingMoeV3SharedExpertFusionLayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        initialize_moe_config()
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )
        # A CUDA device that the model's fusion gate accepts.
        self.enterContext(patch.object(bailing_moe_v3, "_is_cuda", True))
        self.enterContext(
            patch("torch.cuda.get_device_capability", return_value=(9, 0))
        )

    @contextlib.contextmanager
    def _model(self, entry_class=BailingMoeV3ForCausalLM, config=None):
        layout = resolve_shared_experts_config(entry_class, config or _config(), None)
        with get_model().override(shared_experts=layout):
            yield layout

    @staticmethod
    def _layer(layer_id, *, swiglu_limit_layer_id=None, config=None):
        return BailingMoE(
            config or _config(),
            quant_config=None,
            layer_id=layer_id,
            prefix=f"model.layers.{layer_id}.mlp",
            swiglu_limit_layer_id=swiglu_limit_layer_id,
        )

    def _assert_fused(self, layer):
        self.assertEqual(layer.num_fused_shared_experts, 1)
        self.assertIsNone(layer.shared_experts)
        self.assertEqual(layer.experts.num_experts, _NUM_EXPERTS + 1)
        self.assertEqual(layer.experts.top_k, _TOP_K + 1)
        config = layer.topk.topk_config
        self.assertEqual(config.top_k, _TOP_K + 1)
        self.assertEqual(config.num_shared_topk_slots, 1)
        self.assertFalse(config.shared_experts.fusion_disabled)
        self.assertEqual(config.shared_experts.num_fused_shared_experts, 1)

    def _assert_standalone(self, layer):
        self.assertEqual(layer.num_fused_shared_experts, 0)
        self.assertIsNotNone(layer.shared_experts)
        self.assertEqual(layer.experts.num_experts, _NUM_EXPERTS)
        self.assertEqual(layer.experts.top_k, _TOP_K)
        config = layer.topk.topk_config
        self.assertEqual(config.top_k, _TOP_K)
        self.assertEqual(config.num_shared_topk_slots, 0)
        self.assertTrue(config.shared_experts.fusion_disabled)
        self.assertEqual(config.shared_experts.num_fused_shared_experts, 0)

    def test_layer_with_matching_limits_fuses(self):
        with self._model() as layout:
            self.assertFalse(layout.fusion_disabled)
            self.assertEqual(layout.num_fused_shared_experts, 1)
            self.assertEqual(layout.unfused_layers, {2, 3})
            self._assert_fused(self._layer(1))

    def test_layer_with_differing_limits_keeps_shared_expert_standalone(self):
        with self._model():
            self._assert_standalone(self._layer(2))

    def test_mtp_layer_reads_limits_after_target_layers(self):
        with self._model(
            BailingMoeForCausalLMNextN, _config("BailingMoeForCausalLMNextN")
        ) as layout:
            self.assertIn(_NUM_HIDDEN_LAYERS, layout.unfused_layers)
            self._assert_standalone(
                self._layer(
                    0,
                    swiglu_limit_layer_id=_NUM_HIDDEN_LAYERS,
                    config=_config("BailingMoeForCausalLMNextN"),
                )
            )

    def test_layers_without_limits_fuse(self):
        config = _config()
        config.expert_swiglu_limit_list = None
        config.share_expert_swiglu_limit_list = None
        with self._model(config=config):
            self._assert_fused(self._layer(2, config=config))

    def test_launch_flag_keeps_every_layer_standalone(self):
        with (
            get_context().override_server_args(
                model_path="dummy", device="cpu", disable_shared_experts_fusion=True
            ),
            self._model() as layout,
        ):
            self.assertTrue(layout.fusion_disabled)
            for layer_id in (1, 2):
                self._assert_standalone(self._layer(layer_id))

    def test_load_balancer_routing_is_kept_on_every_layer_router(self):
        fake_pipeline = SimpleNamespace(
            capabilities=SimpleNamespace(
                routes_shared_expert=True, requires_post_topk_routing=False
            ),
            is_applicable=lambda _cfg: None,
        )
        fake_sglang_adapter = SimpleNamespace(
            to_deployment_config=lambda _ctx, *, routes_shared_expert: SimpleNamespace(
                routes_shared_expert=routes_shared_expert
            )
        )
        fake_adapters = SimpleNamespace(sglang=fake_sglang_adapter)
        with (
            patch(
                "sglang.srt.eplb.moe_load_balancer_glue.get_configured_moe_load_balancer_pipeline",
                return_value=fake_pipeline,
            ),
            patch.dict(
                sys.modules,
                {
                    "evenmoe": SimpleNamespace(adapters=fake_adapters),
                    "evenmoe.adapters": fake_adapters,
                    "evenmoe.adapters.sglang": fake_sglang_adapter,
                },
            ),
            self._model() as layout,
        ):
            self.assertTrue(layout.routed_by_load_balancer)
            fused, standalone = self._layer(1), self._layer(2)
        # The load balancer appends the shared column itself: no router-written slot.
        for layer in (fused, standalone):
            self.assertEqual(layer.topk.topk_config.top_k, _TOP_K)
            self.assertEqual(layer.topk.topk_config.num_shared_topk_slots, 0)
            self.assertTrue(
                layer.topk.topk_config.shared_experts.routed_by_load_balancer
            )
        self.assertEqual(fused.num_fused_shared_experts, 1)
        self.assertEqual(standalone.num_fused_shared_experts, 0)


if __name__ == "__main__":
    unittest.main()
