"""Step5 checkpoint loading and local MXFP4 MegaMoE on SAIL."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.step5 import Step5Config
from sglang.srt.environ import envs
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.step5 import Step5ForCausalLM, Step5MoE
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_platform,
    override_platform,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=201, suite="extra-test-1-gpu-ppu")


class _Step5ExpertsOnly(Step5ForCausalLM):
    """Use the real checkpoint loader without constructing the attention stack."""

    def __init__(self, limit, *, keep_bf16=False):
        nn.Module.__init__(self)
        self._checkpoint_loaded = False
        self.config = Step5Config(
            num_hidden_layers=1,
            hidden_size=1024,
            moe_num_experts=2,
            moe_top_k=2,
            moe_intermediate_size=128,
            swiglu_limits=[limit],
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].moe = Step5MoE(
            config=self.config,
            layer_id=0,
            quant_config=Mxfp4Config(
                is_checkpoint_mxfp4_serialized=True,
                ignored_layers=["model.layers.0.moe.experts"] if keep_bf16 else None,
            ),
            prefix="model.layers.0.moe",
        )


def _checkpoint(*, keep_bf16=False):
    prefix = "model.layers.0.moe."
    yield prefix + "gate.weight", torch.zeros((2, 1024), dtype=torch.bfloat16)
    yield prefix + "router_bias", torch.zeros(2)
    for name, n, k in (("gate", 128, 1024), ("up", 128, 1024), ("down", 1024, 128)):
        if keep_bf16:
            weight = torch.ones((2, n, k), dtype=torch.bfloat16)
            if name == "down":
                weight[1].fill_(2)
            yield f"{prefix}{name}_proj.weight", weight
            continue
        weight = torch.full((2, n, k // 2), 0x22, dtype=torch.uint8)  # packed 1.0
        scale = torch.full((2, n, k // 32), 127, dtype=torch.uint8)
        if name == "down":
            scale[1].fill_(128)  # E8M0 2.0, so scale loading affects the result.
        yield f"{prefix}{name}_proj.weight", weight
        yield f"{prefix}{name}_proj.weight_scale", scale


class TestStep5MegaMoEConfig(CustomTestCase):
    def test_selection_and_chunking(self):
        from sglang.srt.arg_groups.model_overrides import step5
        from sglang.srt.hardware_backend.sail.moe import mega_moe, mega_moe_config

        cfg = NS(
            kv_cache_dtype="auto",
            speculative_algorithm=None,
            enable_hierarchical_cache=False,
            disaggregation_mode="null",
            pp_size=1,
            attn_dp_size=1,
            tp_size=8,
            moe_a2a_backend="megamoe",
            moe_runner_backend="auto",
            enable_eplb=False,
            moe_dense_tp_size=None,
            cuda_graph_config=NS(prefill=NS(backend="disabled")),
            page_size=None,
            boundary_reduction="auto",
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            ep_num_redundant_experts=0,
            ep_dispatch_algorithm=None,
        )
        with override_platform(is_sail=False):
            with self.assertRaisesRegex(ValueError, "only --moe-a2a-backend none"):
                step5._step5_overrides(cfg, None)
        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with (
            override_platform(is_sail=True, device_sm=89),
            cap.override(16),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            patch.object(mega_moe, "require_precision_apis") as require,
        ):
            resolved = step5._step5_overrides(cfg, None)
            self.assertTrue(resolved["disable_attn_tp_gather"])
            self.assertEqual(resolved["moe_runner_backend"], "deep_gemm")
            for arch in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
                model = NS(hf_config=NS(architectures=[arch]), quantization="mxfp4")
                self.assertIsNone(mega_moe_config.resolve_token_budget(cfg, model, cfg))
                require.assert_called_with("mxf4xmxf4")
            with cap.override(0), self.assertRaisesRegex(ValueError, "positive"):
                mega_moe_config.resolve_token_budget(cfg, model, cfg)
            with (
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
                self.assertRaisesRegex(ValueError, "W4A4"),
            ):
                mega_moe_config.resolve_token_budget(cfg, model, cfg)
            cfg.ep_num_redundant_experts = 1
            with self.assertRaisesRegex(ValueError, "redundant"):
                step5._step5_overrides(cfg, None)


@unittest.skipUnless(
    torch.cuda.is_available()
    and get_platform().is_sail
    and get_platform().device_sm == 89,
    "Step5 MXFP4 MegaMoE requires SAIL SM89",
)
class TestStep5Mxfp4MoE(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

    def setUp(self):
        super().setUp()
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        self.enterContext(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16)
        )

    def test_bf16_exceptions_use_both_experts(self):
        # Equal gate logits give each expert half the output weight.
        with torch.device("cuda"), torch.inference_mode():
            model = _Step5ExpertsOnly(limit=1.0, keep_bf16=True)
            model.load_weights(_checkpoint(keep_bf16=True))
            DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
            inputs = torch.ones((3, 1024), dtype=torch.bfloat16)
            actual = model.model.layers[0].moe(inputs)
            torch.testing.assert_close(
                actual, torch.full_like(inputs, 192), rtol=0, atol=0
            )

    def test_post_silu_and_dropped_routes_across_chunks(self):
        # At limit=1, clamping before SiLU would quantize sigmoid(1) to 0.75.
        # At limit=7, MXFP4 rounds 7*7 to 48, giving 128*48 per unit down weight.
        with torch.device("cuda"), torch.inference_mode():
            inputs = torch.ones((18, 1024), dtype=torch.bfloat16)
            topk = StandardTopKOutput(
                topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]] * 6),
                topk_ids=torch.tensor(
                    [[0, 1], [-1, 1], [-1, -1]] * 6, dtype=torch.int32
                ),
                router_logits=torch.empty((18, 2)),
            )
            for limit, values in ((1.0, [224, 128, 0]), (7.0, [10752, 6144, 0])):
                with self.subTest(limit=limit):
                    model = _Step5ExpertsOnly(limit)
                    model.load_weights(_checkpoint())
                    DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
                    experts = model.model.layers[0].moe.experts
                    self.assertIsNone(experts.runner)
                    actual = experts(inputs, topk)
                    expected = torch.tensor(values * 6, dtype=torch.bfloat16)
                    torch.testing.assert_close(
                        actual, expected[:, None].expand_as(inputs), rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
