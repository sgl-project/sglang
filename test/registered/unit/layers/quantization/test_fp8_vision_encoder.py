"""Opt-in online FP8 for the Qwen3-VL vision encoder, using a stub vision tower."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8Config

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

OPT_IN = envs.SGLANG_FP8_QUANTIZE_VISION_ENCODER


class TestFp8VisionEncoderOptIn(CustomTestCase):
    @staticmethod
    def _vision_quant_config(model_cls, quant_config):
        """Build ``model_cls`` with a stub vision tower; return its quant config."""
        from sglang.srt.configs.qwen3_vl import Qwen3VLConfig
        from sglang.srt.models import qwen3_vl
        from sglang.srt.runtime_context import get_context, get_parallel

        config = Qwen3VLConfig(vision_config={"deepstack_visual_indexes": []})
        config.encoder_only = True
        config.rope_scaling = {}
        config.vocab_size = config.text_config.vocab_size
        with (
            get_context().override_server_args(),
            get_parallel().override(pp_group=None),
            patch.object(
                qwen3_vl, "Qwen3VLMoeVisionModel", return_value=torch.nn.Identity()
            ) as vision,
        ):
            model_cls(config=config, quant_config=quant_config)
        return vision.call_args.kwargs["quant_config"]

    def test_online_fp8_keeps_the_vision_encoder_unquantized_by_default(self):
        with OPT_IN.override(False):
            self.assertFalse(Fp8Config().quantizes_vision_encoder())

    def test_opt_in_covers_online_per_tensor_fp8_only(self):
        with OPT_IN.override(True):
            self.assertTrue(Fp8Config().quantizes_vision_encoder())
            serialized = Fp8Config(is_checkpoint_fp8_serialized=True)
            self.assertFalse(serialized.quantizes_vision_encoder())
            self.assertFalse(Fp8Config(use_mxfp8=True).quantizes_vision_encoder())

    def test_qwen_vision_tower_gets_the_config_only_with_the_opt_in(self):
        from sglang.srt.models import qwen3_vl

        model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
        quant_config = Fp8Config()
        with OPT_IN.override(False):
            self.assertIsNone(
                self._vision_quant_config(
                    model_cls=model_cls, quant_config=quant_config
                )
            )
        with OPT_IN.override(True):
            self.assertIs(
                self._vision_quant_config(
                    model_cls=model_cls, quant_config=quant_config
                ),
                quant_config,
            )

    def test_derived_model_without_the_mapper_gets_a_mapped_copy(self):
        """As Qwen3.5: the vision tower maps a copy; the original is unchanged."""
        from sglang.srt.models import qwen3_vl

        class NoMapperQwen3VL(qwen3_vl.Qwen3VLForConditionalGeneration):
            hf_to_sglang_mapper = None

        mapper = qwen3_vl.Qwen3VLForConditionalGeneration.hf_to_sglang_mapper
        ignored = ["model.visual.blocks.0.attn.qkv"]
        mapped = mapper.apply_list(ignored)
        self.assertNotEqual(mapped, ignored)
        quant_config = Fp8Config(ignored_layers=list(ignored))
        with OPT_IN.override(True):
            vision_config = self._vision_quant_config(
                model_cls=NoMapperQwen3VL, quant_config=quant_config
            )
        self.assertIsInstance(vision_config, Fp8Config)
        self.assertIsNot(vision_config, quant_config)
        self.assertEqual(vision_config.ignored_layers, mapped)
        self.assertEqual(quant_config.ignored_layers, ignored)


if __name__ == "__main__":
    unittest.main()
