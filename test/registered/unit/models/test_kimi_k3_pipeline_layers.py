"""K3 wrappers: the local layer range for runner buffer sizing and text-only serving."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.model_config import is_encoderless_language_only_model
from sglang.srt.model_executor.model_runner_components import misc_utils
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    resolve_layer_indices,
)
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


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
                    pp_group=SimpleNamespace(
                        is_first_rank=start == 0, is_last_rank=False
                    )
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


class TestKimiK3LanguageModelOnly(CustomTestCase):
    def _build(self, *, language_only: bool, language_model_only: bool):
        config = SimpleNamespace(
            language_only=language_only,
            language_model_only=language_model_only,
            encoder_only=False,
            vision_config=object(),
            text_config=object(),
        )
        language_model = MagicMock()
        language_model.pp_group = SimpleNamespace(is_first_rank=True)
        with (
            patch.object(kimi_k3, "KimiK3VisionTower") as tower,
            patch.object(kimi_k3, "KimiK3MultiModalProjector") as projector,
            patch.object(
                kimi_k3, "KimiK3LinearForCausalLM", return_value=language_model
            ),
        ):
            model = kimi_k3.KimiK3ForConditionalGeneration(config)
        return model, tower, projector

    def test_vision_modules_are_built_only_for_multimodal_serving(self):
        """Either text-only flag builds no vision tower or projector; neither builds both."""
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
        model, tower, projector = self._build(
            language_only=False, language_model_only=False
        )
        self.assertIs(model.vision_tower, tower.return_value)
        self.assertIs(model.mm_projector, projector.return_value)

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

    def test_language_only_needs_a_remote_encoder_for_images(self):
        """A --language-only Kimi server builds no encoder, so startup refuses adaptive
        dispatch and the tokenizer refuses local image work instead of failing prefill."""
        for arch in (
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        ):
            with self.subTest(arch=arch):
                self.assertTrue(is_encoderless_language_only_model([arch]))
        # Models that keep their encoder under --language-only still fall back locally.
        self.assertFalse(
            is_encoderless_language_only_model(["Qwen2VLForConditionalGeneration"])
        )


class TestKimiK3VisionSkipping(CustomTestCase):
    def _build(
        self,
        *,
        model_cls=kimi_k3.KimiK3ForConditionalGeneration,
        is_first_rank: bool = True,
        encoder_only: bool = False,
        disaggregation_mode: str = "null",
        transfer_backend: str = "mooncake",
        enable_pd_role_switch: bool = False,
    ):
        config = SimpleNamespace(
            language_only=False,
            language_model_only=False,
            encoder_only=encoder_only,
            vision_config=object(),
            text_config=object(),
        )
        language_model = MagicMock()
        language_model.pp_group = SimpleNamespace(is_first_rank=is_first_rank)
        disagg = SimpleNamespace(
            disaggregation_mode=disaggregation_mode,
            disaggregation_transfer_backend=transfer_backend,
            enable_pd_role_switch=enable_pd_role_switch,
        )
        with (
            patch.object(kimi_k3, "get_disagg", return_value=disagg),
            patch.object(kimi_k3, "KimiK3VisionTower") as tower,
            patch.object(kimi_k3, "KimiK3MultiModalProjector") as projector,
            patch.object(
                kimi_k3, "KimiK3LinearForCausalLM", return_value=language_model
            ) as lm_cls,
        ):
            model = model_cls(config)
        return model, tower, projector, lm_cls

    def test_non_first_pp_rank_skips_vision_init_precompile_and_weights(self):
        """Non-first PP ranks skip vision module construction, precompile, and weights."""
        weight = torch.zeros(1)
        checkpoint = [
            ("vision_tower.patch_embed.proj.weight", weight),
            ("mm_projector.proj.0.weight", weight),
            ("language_model.model.norm.weight", weight),
        ]
        for model_cls in (
            kimi_k3.KimiK3ForConditionalGeneration,
            kimi_k3.KimiK31ForConditionalGeneration,
        ):
            with self.subTest(model_cls=model_cls.__name__):
                model, tower, projector, lm_cls = self._build(
                    model_cls=model_cls, is_first_rank=False, encoder_only=False
                )
                lm_cls.assert_called_once()
                tower.assert_not_called()
                projector.assert_not_called()
                self.assertIsNone(model.vision_tower)
                self.assertIsNone(model.mm_projector)
                model.precompile_kernels_after_loading()
                streamed = []
                model.language_model.load_weights.side_effect = streamed.extend
                with self.assertNoLogs(kimi_k3.logger, level="WARNING"):
                    model.load_weights(iter(checkpoint))
                self.assertEqual([name for name, _ in streamed], ["model.norm.weight"])

    def test_first_pp_rank_and_encoder_only_build_vision_modules(self):
        """PP rank 0 and encoder-only mode still build the vision tower and projector."""
        model, tower, projector, lm_cls = self._build(
            is_first_rank=True, encoder_only=False
        )
        lm_cls.assert_called_once()
        tower.assert_called_once_with(model.config.vision_config)
        projector.assert_called_once_with(model.config.vision_config)
        self.assertIs(model.vision_tower, tower.return_value)
        self.assertIs(model.mm_projector, projector.return_value)

        model, tower, projector, lm_cls = self._build(
            is_first_rank=False, encoder_only=True
        )
        lm_cls.assert_not_called()
        self.assertIsNone(model.language_model)
        tower.assert_called_once_with(model.config.vision_config)
        projector.assert_called_once_with(model.config.vision_config)
        self.assertIs(model.vision_tower, tower.return_value)
        self.assertIs(model.mm_projector, projector.return_value)

    def test_pd_decode_skips_vision_init_precompile_and_weights(self):
        """Non-role-switching PD decode ranks skip vision modules, precompile, and weights."""
        weight = torch.zeros(1)
        checkpoint = [
            ("vision_tower.patch_embed.proj.weight", weight),
            ("mm_projector.proj.0.weight", weight),
            ("language_model.model.norm.weight", weight),
        ]
        for model_cls in (
            kimi_k3.KimiK3ForConditionalGeneration,
            kimi_k3.KimiK31ForConditionalGeneration,
        ):
            with self.subTest(model_cls=model_cls.__name__):
                model, tower, projector, lm_cls = self._build(
                    model_cls=model_cls,
                    is_first_rank=True,
                    disaggregation_mode="decode",
                    transfer_backend="mooncake",
                    enable_pd_role_switch=False,
                )
                lm_cls.assert_called_once()
                self.assertTrue(model._skip_vision)
                tower.assert_not_called()
                projector.assert_not_called()
                self.assertIsNone(model.vision_tower)
                self.assertIsNone(model.mm_projector)
                model.precompile_kernels_after_loading()
                streamed = []
                model.language_model.load_weights.side_effect = streamed.extend
                with self.assertNoLogs(kimi_k3.logger, level="WARNING"):
                    model.load_weights(iter(checkpoint))
                self.assertEqual([name for name, _ in streamed], ["model.norm.weight"])

    def test_pd_decode_keeps_vision_for_role_switch_fake_transfer_or_prefill(self):
        """PD decode keeps vision when role switch or fake transfer is enabled, or on prefill."""
        for label, overrides in (
            ("role_switch", dict(enable_pd_role_switch=True)),
            ("fake_transfer", dict(transfer_backend="fake")),
            ("prefill_pp0", dict(disaggregation_mode="prefill")),
        ):
            with self.subTest(case=label):
                kwargs = dict(
                    is_first_rank=True,
                    disaggregation_mode="decode",
                    transfer_backend="mooncake",
                    enable_pd_role_switch=False,
                )
                kwargs.update(overrides)
                model, tower, projector, _ = self._build(**kwargs)
                self.assertFalse(model._skip_vision)
                tower.assert_called_once_with(model.config.vision_config)
                projector.assert_called_once_with(model.config.vision_config)


if __name__ == "__main__":
    unittest.main()
