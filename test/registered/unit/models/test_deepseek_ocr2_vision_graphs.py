"""OCR-2 vision CUDA graphs return exactly what the eager per-image encode does."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.deepseek_ocr import (
    BASE_SIZE,
    MAX_CROPS,
    MIN_CROPS,
    OCR2_IMAGE_SIZE,
    MlpProjectorConfig,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.models import deepseek_ocr
from sglang.srt.models.deepseek_ocr import DeepseekOCRForCausalLM
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

INPUT_DIM = 896
EMBED_DIM = 1280
CROP_COUNTS = [0, *range(MIN_CROPS, MAX_CROPS + 1)]


class _VisionOnlyOCR2(DeepseekOCRForCausalLM):
    """The real OCR-2 vision stack without its language model."""

    def _build_language_model(self, config, quant_config, prefix):
        return None


def _vision_model() -> DeepseekOCRForCausalLM:
    torch.manual_seed(20261223)
    config = SimpleNamespace(
        vision_config=None,
        text_config=None,
        projector_config=MlpProjectorConfig(
            projector_type="linear", input_dim=INPUT_DIM, n_embed=EMBED_DIM
        ),
        tile_tag="2D",
        global_view_pos="head",
    )
    model = _VisionOnlyOCR2(config=config)
    for name, param in model.named_parameters():
        if "rel_pos" in name:  # zero-initialized, which would hide a stale table
            torch.nn.init.normal_(param, std=0.02)
    return model.to("cuda", torch.bfloat16).eval().requires_grad_(False)


def _pixels(n_crops: int):
    """Raw uint8 global view and local crops of one image, as the processor sends."""
    image = torch.randint(0, 256, (1, 3, BASE_SIZE, BASE_SIZE), device="cuda")
    # Without crops the processor sends one all-zero placeholder.
    crops = torch.randint(
        0,
        256 if n_crops else 1,
        (max(n_crops, 1), 3, OCR2_IMAGE_SIZE, OCR2_IMAGE_SIZE),
        device="cuda",
    )
    return image.byte(), crops.byte()


def _item(image: torch.Tensor, crops: torch.Tensor, **flags):
    return SimpleNamespace(
        feature=image,
        images_crop=crops[None],
        images_spatial_crop=torch.tensor([[1, crops.shape[0]]]),
        **flags,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestOCR2VisionGraphs(CustomTestCase):
    def setUp(self):
        self.model = _vision_model()
        graph_enabled = patch.object(
            deepseek_ocr, "cuda_graph_fully_disabled", return_value=False
        )
        graph_enabled.start()
        self.addCleanup(graph_enabled.stop)

    def _views(self, n_crops: int):
        image, crops = (
            self.model._pixels_as(x, torch.bfloat16) for x in _pixels(n_crops)
        )
        return image, crops if n_crops else None

    def _assert_replays_match_eager(self):
        graphs = self.model._ocr2_vision_graphs
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS)
        for n_crops in CROP_COUNTS:
            with self.subTest(n_crops=n_crops), torch.no_grad():
                views = self._views(n_crops)
                expected = self.model._encode_ocr2_image(*views)
                self.assertTrue(torch.equal(graphs.encode(*views), expected))

    def test_real_encoder_replays_match_eager_for_every_crop_count(self):
        self.model.precompile_kernels_after_loading()
        self._assert_replays_match_eager()

    def test_uint8_pixels_are_restored_before_the_graphs(self):
        items, float_items = [], []
        for n_crops in (0, MIN_CROPS):
            raw = _pixels(n_crops)
            floats = [self.model._pixels_as(x, torch.float32) for x in raw]
            self.assertLessEqual(floats[0].abs().max(), 1)
            flag = {"has_local_crops": n_crops > 0}
            float_items.append(_item(*floats, **flag))
            # The placeholder is recognized without the flag too.
            items.append(_item(*raw))
        expected = self.model._process_image_input(float_items)
        self.model.precompile_kernels_after_loading()
        with patch.object(
            self.model, "_encode_ocr2_features", side_effect=AssertionError("eager")
        ):
            actual = self.model._process_image_input(items)
        self.assertTrue(torch.equal(actual, expected))

    def test_weight_updates_recapture_the_graphs(self):
        self.model.precompile_kernels_after_loading()
        views = self._views(MIN_CROPS)

        def replay():
            return self.model._ocr2_vision_graphs.encode(*views)

        def halved(part=""):
            params = self.model.named_parameters()
            return [(n, p * 0.5) for n, p in params if part in n]

        before = replay()
        self.model.load_weights([(f"model.{n}", p) for n, p in halved()])
        self._assert_replays_match_eager()
        reloaded = replay()
        self.assertFalse(torch.equal(reloaded, before))
        # A direct update bypasses load_weights.
        _model_load_weights_direct(self.model, halved("rel_pos"))
        self._assert_replays_match_eager()
        self.assertFalse(torch.equal(replay(), reloaded))


if __name__ == "__main__":
    unittest.main()
