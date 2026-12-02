"""K3 wrappers: the local layer range for runner buffer sizing and text-only serving."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.model_executor.model_runner_components import misc_utils
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    resolve_layer_indices,
)
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.models import kimi_k3
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestKimiK3PipelineLayers(CustomTestCase):
    def _build_text_model(self, start, end):
        with (
            patch.object(
                kimi_k3,
                "KimiK3LinearModel",
                return_value=SimpleNamespace(start_layer=start, end_layer=end),
            ),
            patch.object(
                kimi_k3,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_group=SimpleNamespace(is_last_rank=False)
                ),
            ),
            patch.object(kimi_k3, "LogitsProcessor"),
        ):
            return kimi_k3.KimiK3LinearForCausalLM(
                SimpleNamespace(vocab_size=16, hidden_size=8)
            )

    def _assert_runner_bank(self, model, arch, start, end):
        text_config = SimpleNamespace(attn_res_block_size=4)
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch]),
            hf_text_config=text_config,
            num_hidden_layers=6,
            num_attention_layers=6,
            num_nextn_predict_layers=None,
            swa_attention_layer_ids=None,
        )
        info = resolve_layer_indices(
            model=model, model_config=model_config, is_draft_worker=False
        )
        self.assertEqual((info.start_layer, info.end_layer), (start, end))
        self.assertEqual(info.num_effective_layers, end - start)
        with patch.object(
            misc_utils,
            "get_parallel",
            return_value=SimpleNamespace(pp_size=2, pp_rank=1),
        ):
            blocks = misc_utils.resolve_pp_proxy_residual_num_blocks(
                model_config=model_config, start_layer=info.start_layer
            )
        self.assertEqual(blocks, (start + 3) // 4)
        buffers = allocate_pp_proxy_tensors(
            max_num_tokens=3,
            max_hidden_tokens=3,
            hidden_size=8,
            dtype=torch.float32,
            pp_proxy_residual_num_blocks=blocks,
        )
        self.assertEqual(buffers["attn_res_bank"].shape, (3, blocks, 8))

    def test_text_model_sizes_inherited_bank_at_both_cuts(self):
        for start in (3, 4):
            with self.subTest(start=start):
                self._assert_runner_bank(
                    self._build_text_model(start, 6),
                    "KimiK3LinearForCausalLM",
                    start,
                    6,
                )

    def test_multimodal_model_exposes_language_layer_range(self):
        for start in (3, 4):
            with (
                self.subTest(start=start),
                patch.object(kimi_k3, "KimiK3VisionTower"),
                patch.object(kimi_k3, "KimiK3MultiModalProjector"),
                patch.object(
                    kimi_k3,
                    "KimiK3LinearForCausalLM",
                    return_value=self._build_text_model(start, 6),
                ),
            ):
                model = kimi_k3.KimiK3ForConditionalGeneration(
                    SimpleNamespace(
                        encoder_only=False,
                        language_only=False,
                        language_model_only=False,
                        vision_config=SimpleNamespace(),
                        text_config=SimpleNamespace(),
                    )
                )
                self._assert_runner_bank(
                    model, "KimiK3ForConditionalGeneration", start, 6
                )

    def test_language_only_modes_preserve_the_pipeline_layer_range(self):
        """Skipping vision must retain the text model's local layer range and buffers."""
        for mode_name in ("language_only", "language_model_only"):
            with (
                self.subTest(mode=mode_name),
                patch.object(
                    kimi_k3,
                    "KimiK3VisionTower",
                    side_effect=AssertionError("Language-only mode constructed vision"),
                ),
                patch.object(
                    kimi_k3,
                    "KimiK3MultiModalProjector",
                    side_effect=AssertionError(
                        "Language-only mode constructed projector"
                    ),
                ),
                patch.object(
                    kimi_k3,
                    "KimiK3LinearForCausalLM",
                    return_value=self._build_text_model(3, 6),
                ),
            ):
                model = kimi_k3.KimiK3ForConditionalGeneration(
                    SimpleNamespace(
                        encoder_only=False,
                        language_only=mode_name == "language_only",
                        language_model_only=mode_name == "language_model_only",
                        vision_config=SimpleNamespace(),
                        text_config=SimpleNamespace(),
                    )
                )
                self.assertIsNone(model.vision_tower)
                self.assertIsNone(model.mm_projector)
                self.assertIsNotNone(model.language_model)
                self._assert_runner_bank(model, "KimiK3ForConditionalGeneration", 3, 6)


class TestKimiK3LanguageModelOnly(CustomTestCase):
    def test_kimi_k3_architectures_accept_language_model_only(self):
        # The names Kimi-K3 and Kimi-K3.1-Pro checkpoints declare in config.json.
        for arch in (
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        ):
            self.assertIn(arch, ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES)

    def _build(self, *, language_only: bool, language_model_only: bool):
        config = SimpleNamespace(
            language_only=language_only,
            language_model_only=language_model_only,
            encoder_only=False,
            vision_config=object(),
            text_config=object(),
        )
        with (
            patch.object(kimi_k3, "KimiK3VisionTower") as tower,
            patch.object(kimi_k3, "KimiK3MultiModalProjector") as projector,
            patch.object(kimi_k3, "KimiK3LinearForCausalLM", return_value=MagicMock()),
        ):
            model = kimi_k3.KimiK3ForConditionalGeneration(config)
        return model, tower, projector

    def test_either_flag_builds_no_vision_modules(self):
        """Text-only serving builds no vision tower or projector, under either flag."""
        for flags in (
            dict(language_only=False, language_model_only=True),
            dict(language_only=True, language_model_only=False),
        ):
            with self.subTest(**flags):
                model, tower, projector = self._build(**flags)
                tower.assert_not_called()
                projector.assert_not_called()
                self.assertIsNone(model.vision_tower)
                self.assertIsNone(model.mm_projector)

    def test_either_flag_skips_vision_precompile_and_weights(self):
        """Text-only serving skips vision precompile after loading.

        It drops vision checkpoint tensors without treating them as unmapped."""
        weight = torch.zeros(1)
        checkpoint = [
            ("vision_tower.patch_embed.proj.weight", weight),
            ("mm_projector.proj.0.weight", weight),
            ("language_model.model.norm.weight", weight),
        ]
        for flags in (
            dict(language_only=False, language_model_only=True),
            dict(language_only=True, language_model_only=False),
        ):
            with self.subTest(**flags):
                model, _, _ = self._build(**flags)
                model.precompile_kernels_after_loading()
                streamed = []
                model.language_model.load_weights.side_effect = streamed.extend
                with self.assertNoLogs(kimi_k3.logger, level="WARNING"):
                    model.load_weights(iter(checkpoint))
                self.assertEqual([name for name, _ in streamed], ["model.norm.weight"])

    def test_get_image_feature_raises_clear_error_without_vision_tower(self):
        """Without a vision tower, image inputs raise a flag-specific ValueError."""
        cases = (
            (
                dict(language_only=True, language_model_only=False),
                "--encoder-urls",
            ),
            (
                dict(language_only=False, language_model_only=True),
                "--language-model-only",
            ),
        )
        for flags, expected_msg in cases:
            with self.subTest(**flags):
                model, _, _ = self._build(**flags)
                with self.assertRaisesRegex(ValueError, expected_msg):
                    model.get_image_feature([])

    def test_language_only_refuses_images_it_would_process_locally(self):
        """A --language-only Kimi server has no encoder, so an image left for local
        processing (no encoder registered) is refused instead of failing prefill."""
        from fastapi import HTTPException

        from sglang.srt.managers.tokenizer_manager import (
            _reject_local_mm_without_encoder,
        )

        for arch in (
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        ):
            with self.subTest(arch=arch), self.assertRaises(HTTPException) as ctx:
                _reject_local_mm_without_encoder([arch])
            self.assertEqual(ctx.exception.status_code, 503)
        # Models that keep their encoder under --language-only still fall back locally.
        _reject_local_mm_without_encoder(["Qwen2VLForConditionalGeneration"])

    def test_multimodal_serving_still_builds_vision_modules(self):
        model, tower, projector = self._build(
            language_only=False, language_model_only=False
        )
        self.assertIs(model.vision_tower, tower.return_value)
        self.assertIs(model.mm_projector, projector.return_value)


if __name__ == "__main__":
    unittest.main()
