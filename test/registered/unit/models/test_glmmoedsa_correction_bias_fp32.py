"""Unit tests for the GLM-5.2 (GlmMoeDsa) fp32 MoE correction-bias fix.

GlmMoeDsa's MoE ``e_score_correction_bias`` values are ~34. bf16 has ULP 0.25 at
that magnitude, so downcasting collapses the ~174 distinct biases to ~3 levels,
which scrambles top-k expert routing (noaux_tc picks experts by sigmoid-score +
bias, and the ~34 bias dominates the [0, 1] sigmoid term). The fix keeps the bias
in fp32 for GlmMoeDsa at both the parameter-construction site (MoEGate) and the
aiter routing boundary (layers/moe/topk.py). GLM-5.3-Flash (glm5_next_text) and
DeepSeek-V4.1 (deepseek_v41) keep it fp32 as well, and select_experts hands an
fp32 bias to aiter unchanged. These tests are pure dtype / CPU logic -- no
server, no weight loading, no GPU required.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.moe.topk as topk_mod
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.models.deepseek_v2 import MoEGate
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=12, stage="base-b", runner_config="1-gpu-small-amd")

GLM_MAIN_ARCH = "GlmMoeDsaForCausalLM"
NON_GLM_ARCH = "DeepseekV3ForCausalLM"

# Biases spanning a ~0.5-wide window around 34: distinct in fp32 (fp32 ULP ~4e-6
# there), but within ~2-3 bf16 bins (bf16 ULP 0.25 at magnitude 34).
NUM_EXPERTS = 174
BIAS_BASE = 34.0


class TestMoEGateCorrectionBiasDtype(CustomTestCase):
    """Behavioral guard on the production dtype block in MoEGate.__init__.

    Fails on pre-fix code (GlmMoeDsa was downcast to bf16 like every other aiter
    fp8 model); passes once the arch-gate skips the downcast for GlmMoeDsa.
    """

    def _build_gate(self, arch: str) -> MoEGate:
        config = SimpleNamespace(
            n_routed_experts=NUM_EXPERTS,
            hidden_size=16,
            topk_method="noaux_tc",
            model_type="deepseek_v3" if arch == NON_GLM_ARCH else "glm_moe_dsa",
            architectures=[arch],
        )
        quant_config = SimpleNamespace(get_name=lambda: "fp8")
        # Force the aiter fp8 path (the branch that downcasts to bf16 for non-GLM);
        # _is_cpu=False avoids the AMX PackWeightMethod branch so the test is
        # deterministic across CPU and GPU CI runners.
        import sglang.srt.models.deepseek_v2 as dv2

        with patch.object(dv2, "_use_aiter", True), patch.object(dv2, "_is_cpu", False):
            return MoEGate(config=config, quant_config=quant_config)

    def test_glm_main_keeps_fp32(self):
        gate = self._build_gate(GLM_MAIN_ARCH)
        self.assertEqual(gate.e_score_correction_bias.dtype, torch.float32)


AITER_DOWNCAST_QUANTS = ("fp8", "compressed_tensors", "quark")
GLM5_NEXT_TEXT = "glm5_next_text"  # GLM-5.3-Flash's text config, no architectures


def _build_gate_for(model_type, architectures, quant_name: str) -> MoEGate:
    config = SimpleNamespace(
        n_routed_experts=NUM_EXPERTS,
        hidden_size=16,
        topk_method="noaux_tc",
        model_type=model_type,
        architectures=architectures,
    )
    quant_config = SimpleNamespace(get_name=lambda: quant_name)
    import sglang.srt.models.deepseek_v2 as dv2

    with patch.object(dv2, "_use_aiter", True), patch.object(dv2, "_is_cpu", False):
        return MoEGate(config=config, quant_config=quant_config)


class TestGlm5NextTextCorrectionBiasDtype(CustomTestCase):
    """GLM-5.3-Flash keeps the fp32 bias under every quantization that aiter downcasts."""

    def test_glm5_next_text_keeps_fp32(self):
        for quant_name in AITER_DOWNCAST_QUANTS:
            with self.subTest(quant=quant_name):
                gate = _build_gate_for(GLM5_NEXT_TEXT, None, quant_name)
                self.assertEqual(gate.e_score_correction_bias.dtype, torch.float32)


DEEPSEEK_V41 = "deepseek_v41"  # DeepSeek-V4.1's config
DEEPSEEK_V41_ARCH = "DeepseekV4ForCausalLM"  # as DeepseekV41Config normalizes it


class TestDeepseekV41CorrectionBiasDtype(CustomTestCase):
    """DeepSeek-V4.1 keeps the fp32 bias under every quantization that aiter downcasts."""

    def test_deepseek_v41_keeps_fp32(self):
        for quant_name in AITER_DOWNCAST_QUANTS:
            with self.subTest(quant=quant_name):
                gate = _build_gate_for(DEEPSEEK_V41, [DEEPSEEK_V41_ARCH], quant_name)
                self.assertEqual(gate.e_score_correction_bias.dtype, torch.float32)

    def test_other_aiter_fp8_models_still_downcast(self):
        gate = _build_gate_for("deepseek_v3", [NON_GLM_ARCH], "fp8")
        self.assertEqual(gate.e_score_correction_bias.dtype, torch.bfloat16)


class _ReachedRouter(Exception):
    pass


class TestAiterRoutingBiasDtype(CustomTestCase):
    """The bias dtype select_experts hands the aiter grouped router, with bf16 logits as
    the HIP gate emits them."""

    def _bias_dtype_at_router(self, bias_dtype: torch.dtype) -> torch.dtype:
        bias = (BIAS_BASE + torch.linspace(0, 0.5, NUM_EXPERTS)).to(bias_dtype)
        config = TopKConfig(
            top_k=8,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            correction_bias=bias,
        )

        def router(*, correction_bias, **kwargs):
            raise _ReachedRouter(correction_bias.dtype)

        logits = torch.randn(4, NUM_EXPERTS).bfloat16()
        with (
            patch.object(topk_mod, "_use_aiter", True),
            patch.object(topk_mod, "biased_grouped_topk", router),
            self.assertRaises(_ReachedRouter) as reached,
        ):
            select_experts(torch.empty(4, 16), logits, config)
        return reached.exception.args[0]

    def test_fp32_bias_reaches_the_router_fp32(self):
        self.assertEqual(self._bias_dtype_at_router(torch.float32), torch.float32)


if __name__ == "__main__":
    unittest.main()
