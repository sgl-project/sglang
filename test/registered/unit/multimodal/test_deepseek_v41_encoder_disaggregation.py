"""DeepSeek-V4.1 encoder disaggregation (EPD) preprocessing and rebuild paths."""

import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _v41_supports_image_inputs,
)
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    num_image_tokens,
    plan_image_grid,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor

IMAGE_TOKEN_ID = 100

VISION_CONFIG = SimpleNamespace(
    model_type="deepseek_v41",
    image_token_id=IMAGE_TOKEN_ID,
    vision_n_layers=2,
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
)


class TestDeepseekV41EncoderPreprocess(unittest.TestCase):
    def test_encoder_hook_returns_item_wise_patches_and_llm_grids(self):
        self_obj = SimpleNamespace(config=VISION_CONFIG)
        image = Image.new("RGB", (560, 560), (10, 120, 200))
        out = DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
            self_obj, [image], Modality.IMAGE, None
        )
        lh, lw, _, _ = plan_image_grid(560, 560, VISION_CONFIG)
        grid = out["image_grid_thw"].tolist()
        self.assertEqual(grid, [[1, lh, lw]])
        self.assertEqual(len(out.mm_items), 1)
        item = out.mm_items[0]
        self.assertEqual(item.modality, Modality.IMAGE)
        self.assertEqual(item.n_vit_h * item.n_vit_w, item.feature.shape[0])
        self.assertEqual(item.feature.shape[1:], (3, 14, 14))

    def test_encoder_hook_rejects_non_image_modality(self):
        self_obj = SimpleNamespace(config=VISION_CONFIG)
        with self.assertRaises(ValueError):
            DeepseekV4ForCausalLM.preprocess_mm_for_encoder(
                self_obj, [], Modality.AUDIO, None
            )

    def test_token_count_uses_sentinel_span_length(self):
        preprocessor = SimpleNamespace(model_type="deepseek_v41")
        self.assertEqual(
            EncoderPreprocessor.get_num_tokens(preprocessor, [1, 2, 3], Modality.IMAGE),
            num_image_tokens(2, 3),
        )

    def test_raw_patch_count_is_rejected_for_output_grids(self):
        preprocessor = SimpleNamespace(model_type="deepseek_v41")
        with self.assertRaises(ValueError):
            EncoderPreprocessor.get_num_patches(preprocessor, [1, 2, 3], Modality.IMAGE)

    def test_language_only_without_vision_rejects_local_encoding(self):
        self_obj = SimpleNamespace(vision=None, config=VISION_CONFIG)
        with self.assertRaises(ValueError):
            DeepseekV4ForCausalLM.get_image_feature(self_obj, [])


class TestDeepseekV41LanguageModelInputs(unittest.TestCase):
    def test_language_only_still_consumes_remote_image_embeddings(self):
        config = SimpleNamespace(**vars(VISION_CONFIG))
        config.language_only = True
        config.image_token_id = 7
        self_obj = SimpleNamespace(vision=None, config=config)
        self_obj._prepare_mm_embeddings = lambda input_ids, fb: torch.ones(3, 4)
        mode = SimpleNamespace(
            is_decode=lambda: False,
            is_decode_or_idle=lambda: False,
            is_target_verify=lambda: False,
        )
        forward_batch = SimpleNamespace(forward_mode=mode, mm_inputs=[object()])
        input_ids = torch.tensor([1, 2, 3], dtype=torch.int64)
        out_ids, out_embeds = DeepseekV4ForCausalLM.prepare_language_model_inputs(
            self_obj, input_ids, forward_batch
        )
        self.assertIsNotNone(out_embeds)
        self.assertEqual(out_ids.tolist(), [1, 2, 3])

    def test_language_only_remaps_pad_sentinels_for_routing(self):
        config = SimpleNamespace(**vars(VISION_CONFIG))
        config.language_only = True
        config.image_token_id = 7
        self_obj = SimpleNamespace(vision=None, config=config)
        mode = SimpleNamespace(
            is_decode=lambda: False,
            is_decode_or_idle=lambda: False,
            is_target_verify=lambda: False,
        )
        forward_batch = SimpleNamespace(forward_mode=mode, mm_inputs=None)
        input_ids = torch.tensor([1, 1_000_005, 3], dtype=torch.int64)
        out_ids, out_embeds = DeepseekV4ForCausalLM.prepare_language_model_inputs(
            self_obj, input_ids, forward_batch
        )
        self.assertIsNone(out_embeds)
        self.assertEqual(out_ids.tolist(), [1, 7, 3])

    def test_supports_image_inputs_ignores_language_only(self):
        config = SimpleNamespace(**vars(VISION_CONFIG), language_only=True)
        self.assertTrue(_v41_supports_image_inputs(config))
        config.language_model_only = True
        self.assertFalse(_v41_supports_image_inputs(config))


class TestDeepseekV41GetMmData(unittest.TestCase):
    def _processor(self):
        return SimpleNamespace(
            image_token_id=IMAGE_TOKEN_ID,
            _processor=SimpleNamespace(encode=lambda prompt: list(prompt)),
        )

    def test_splices_encoder_rows_into_image_spans(self):
        grids = [[1, 2, 2], [1, 1, 3]]
        counts = [num_image_tokens(lh, lw) for _, lh, lw in grids]
        embedding = torch.arange(sum(counts) * 4, dtype=torch.float32).reshape(
            sum(counts), 4
        )
        prompt = [5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, 7]
        out = DeepseekV41ImageProcessor.get_mm_data(
            self._processor(),
            prompt,
            {Modality.IMAGE: embedding},
            img_grid_thw=torch.tensor(grids),
        )
        expected_len = len(prompt) - 2 + sum(counts)
        self.assertEqual(len(out.input_ids), expected_len)
        self.assertEqual(len(out.mm_items), 2)
        first_start = 1
        first_end = first_start + counts[0] - 1
        self.assertEqual(out.mm_items[0].offsets, [(first_start, first_end)])
        self.assertTrue(
            torch.equal(out.mm_items[0].precomputed_embeddings, embedding[: counts[0]])
        )
        second_start = first_end + 2
        self.assertEqual(
            out.mm_items[1].offsets,
            [(second_start, second_start + counts[1] - 1)],
        )
        self.assertTrue(
            torch.equal(out.mm_items[1].precomputed_embeddings, embedding[counts[0] :])
        )

    def test_rejects_placeholder_grid_mismatch(self):
        embedding = torch.zeros(num_image_tokens(1, 1), 4)
        with self.assertRaises(ValueError):
            DeepseekV41ImageProcessor.get_mm_data(
                self._processor(),
                [IMAGE_TOKEN_ID, IMAGE_TOKEN_ID],
                {Modality.IMAGE: embedding},
                img_grid_thw=torch.tensor([[1, 1, 1]]),
            )

    def test_rejects_unconsumed_embedding_rows(self):
        embedding = torch.zeros(num_image_tokens(1, 1) + 1, 4)
        with self.assertRaises(ValueError):
            DeepseekV41ImageProcessor.get_mm_data(
                self._processor(),
                [IMAGE_TOKEN_ID],
                {Modality.IMAGE: embedding},
                img_grid_thw=torch.tensor([[1, 1, 1]]),
            )


if __name__ == "__main__":
    unittest.main()
