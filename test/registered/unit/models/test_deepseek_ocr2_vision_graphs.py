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
from sglang.srt.models import deepseek_ocr
from sglang.srt.models.deepseek_ocr import (
    DeepseekOCRForCausalLM,
    _OCR2VisionGraphs,
)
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


def _views(n_crops: int, size: int = BASE_SIZE):
    image = torch.randn(1, 3, size, size, device="cuda").bfloat16()
    if n_crops == 0:
        return image, None
    crops = torch.randn(
        n_crops, 3, OCR2_IMAGE_SIZE, OCR2_IMAGE_SIZE, device="cuda"
    ).bfloat16()
    return image, crops


def _item(image: torch.Tensor, crops) -> SimpleNamespace:
    has_crops = crops is not None
    if not has_crops:
        crops = torch.zeros(1, 3, OCR2_IMAGE_SIZE, OCR2_IMAGE_SIZE, device="cuda")
    return SimpleNamespace(
        feature=image,
        images_crop=crops[None],
        images_spatial_crop=torch.tensor([[1, crops.shape[0]]]),
        has_local_crops=has_crops,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestOCR2VisionGraphs(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _vision_model()

    def setUp(self):
        self.model._ocr2_vision_graphs = None

    def _precompile(self) -> _OCR2VisionGraphs:
        with patch.object(
            deepseek_ocr, "cuda_graph_fully_disabled", return_value=False
        ):
            self.model.precompile_kernels_after_loading()
        return self.model._ocr2_vision_graphs

    def _eager(self, image, crops):
        with torch.no_grad():
            return self.model._encode_ocr2_image(image, crops)

    def test_real_encoder_replays_match_eager_for_every_crop_count(self):
        graphs = self._precompile()
        # A capture that failed would be missing here and run eagerly.
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS)
        for n_crops in CROP_COUNTS:
            with self.subTest(n_crops=n_crops):
                image, crops = _views(n_crops)
                expected = self._eager(image, crops)
                self.assertTrue(torch.equal(graphs.encode(image, crops), expected))

    def test_image_path_replays_the_graphs(self):
        items = [_item(*_views(n_crops)) for n_crops in (0, MIN_CROPS)]
        expected = self.model._process_image_input(items)
        self._precompile()
        with patch.object(
            self.model, "_encode_ocr2_features", side_effect=AssertionError("eager")
        ):
            actual = self.model._process_image_input(items)
        self.assertTrue(torch.equal(actual, expected))

    def test_uint8_pixels_are_restored_before_the_graphs(self):
        image = torch.randint(0, 256, (1, 3, BASE_SIZE, BASE_SIZE), device="cuda")
        crops = torch.randint(
            0, 256, (2, 3, OCR2_IMAGE_SIZE, OCR2_IMAGE_SIZE), device="cuda"
        )
        item = _item(image.byte(), crops.byte())
        expected = self.model._process_image_input([item])
        self.assertLess(self.model._pixels_as(item.feature, torch.float32).max(), 2)
        self._precompile()
        self.assertTrue(torch.equal(self.model._process_image_input([item]), expected))

    def test_outputs_do_not_alias_the_graph_buffer(self):
        graphs = self._precompile()
        first = graphs.encode(*_views(0))
        kept = first.clone()
        graphs.encode(*_views(0))
        self.assertTrue(torch.equal(first, kept))

    def test_other_shapes_run_eagerly_and_are_not_captured(self):
        graphs = self._precompile()
        for image, crops in (_views(MAX_CROPS + 1), _views(0, size=OCR2_IMAGE_SIZE)):
            expected = self._eager(image, crops)
            self.assertTrue(torch.equal(graphs.encode(image, crops), expected))
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS)

    def test_a_weight_reload_recaptures(self):
        graphs = self._precompile()
        image, crops = _views(MIN_CROPS)
        before = graphs.encode(image, crops)
        self.model.load_weights(
            [(f"model.{n}", p * 0.5) for n, p in self.model.named_parameters()]
        )
        self.assertEqual(graphs.graphs, {})
        expected = self._eager(image, crops)
        self.assertFalse(torch.equal(expected, before))
        self.assertTrue(torch.equal(graphs.encode(image, crops), expected))
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS)

    def test_a_failed_capture_stays_eager(self):
        def encode_image(image, patches):
            if patches is not None and patches.shape[0] == MAX_CROPS:
                patches.sum().item()  # syncs with the host: not capturable
            return self.model._encode_ocr2_image(image, patches)

        graphs = _OCR2VisionGraphs(encode_image, device="cuda", dtype=torch.bfloat16)
        graphs.capture()
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS[:-1])
        image, crops = _views(MAX_CROPS)
        expected = self._eager(image, crops)
        self.assertTrue(torch.equal(graphs.encode(image, crops), expected))
        self.assertEqual(sorted(graphs.graphs), CROP_COUNTS[:-1])

    def test_no_graphs_on_rocm_or_with_cuda_graph_disabled(self):
        for is_cuda, disabled in ((False, False), (True, True)):
            with (
                self.subTest(is_cuda=is_cuda, disabled=disabled),
                patch.object(deepseek_ocr, "is_cuda", return_value=is_cuda),
                patch.object(
                    deepseek_ocr, "cuda_graph_fully_disabled", return_value=disabled
                ),
            ):
                self.model.precompile_kernels_after_loading()
                self.assertIsNone(self.model._ocr2_vision_graphs)


if __name__ == "__main__":
    unittest.main()
