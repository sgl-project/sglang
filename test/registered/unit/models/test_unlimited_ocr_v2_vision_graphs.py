"""Unlimited-OCR v2 vision CUDA graphs replay the eager encoder exactly."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.deepseek_ocr import MlpProjectorConfig
from sglang.srt.models import unlimited_ocr_v2
from sglang.srt.models.unlimited_ocr_v2 import UnlimitedOCRV2ForCausalLM
from sglang.srt.models.unlimited_ocr_v2_support.vision_graph import (
    VIEW_SIZES,
    VisionGraphs,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

HIDDEN = 16
MAX_BATCH = 8


class _FakeEncoder(torch.nn.Module):
    """Stands in for SAM + CLIP + projector: a strided conv and a LayerNorm."""

    def __init__(self):
        super().__init__()
        self.patch = torch.nn.Conv2d(3, HIDDEN, kernel_size=64, stride=64)
        self.norm = torch.nn.LayerNorm(HIDDEN)
        self.eager_calls = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.eager_calls += 1
        return self.norm(self.patch(images).flatten(2).transpose(1, 2))


def _encoder() -> _FakeEncoder:
    torch.manual_seed(20261223)
    return _FakeEncoder().cuda().to(torch.bfloat16)


def _graphs(encoder: _FakeEncoder) -> VisionGraphs:
    graphs = VisionGraphs(
        encoder, max_batch=MAX_BATCH, device="cuda", dtype=torch.bfloat16
    )
    graphs.capture()
    return graphs


class _VisionOnlyModel(UnlimitedOCRV2ForCausalLM):
    """The real vision stack without its language model."""

    def _build_language_model(self, config, quant_config, prefix):
        return None


def _vision_model() -> UnlimitedOCRV2ForCausalLM:
    torch.manual_seed(20261223)
    config = SimpleNamespace(
        vision_config=None,
        text_config=None,
        projector_config=MlpProjectorConfig(
            projector_type="linear", input_dim=2048, n_embed=1280
        ),
        tile_tag="2D",
        global_view_pos="head",
    )
    model = _VisionOnlyModel(config=config)
    for name, param in model.named_parameters():
        if "rel_pos" in name:  # zero-initialized, which would hide a stale table
            torch.nn.init.normal_(param, std=0.02)
    return model.to("cuda", torch.bfloat16).eval().requires_grad_(False)


def _views(batch: int, size: int) -> torch.Tensor:
    return torch.randn(batch, 3, size, size, device="cuda").bfloat16()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestUnlimitedOcrV2VisionGraphs(CustomTestCase):
    def test_replay_matches_eager_for_each_batch_and_view_size(self):
        encoder = _encoder()
        graphs = _graphs(encoder)
        self.assertEqual(len(graphs.graphs), len(VIEW_SIZES) * MAX_BATCH)
        for size in VIEW_SIZES:
            for batch in range(1, MAX_BATCH + 1):
                images = _views(batch, size)
                expected = encoder(images)
                calls = encoder.eager_calls
                self.assertTrue(torch.equal(graphs(images), expected))
                self.assertEqual(encoder.eager_calls, calls)

    def test_outputs_do_not_alias_the_graph_pool(self):
        encoder = _encoder()
        graphs = _graphs(encoder)
        first = graphs(_views(2, 640))
        kept = first.clone()
        graphs(_views(2, 640))
        graphs(_views(1, 1024))
        self.assertTrue(torch.equal(first, kept))

    def test_other_shapes_run_eagerly_and_are_not_captured(self):
        encoder = _encoder()
        graphs = _graphs(encoder)
        captured = set(graphs.graphs)
        for images in (_views(1, 512), _views(MAX_BATCH + 1, 640)):
            calls = encoder.eager_calls
            out = graphs(images)
            self.assertEqual(encoder.eager_calls, calls + 1)
            self.assertTrue(torch.equal(out, encoder(images)))
        self.assertEqual(set(graphs.graphs), captured)

    def test_replay_on_another_stream_waits_for_the_previous_replay(self):
        encoder = _encoder()
        graphs = _graphs(encoder)
        first_images, second_images = _views(2, 640), _views(2, 640)
        expected_first, expected_second = encoder(first_images), encoder(second_images)
        torch.cuda.synchronize()
        forward, side = torch.cuda.Stream(), torch.cuda.Stream()
        side_done = torch.cuda.Event()
        with torch.cuda.stream(forward):
            # Hold the forward stream: its replay stays queued for a while.
            torch.cuda._sleep(1_000_000_000)
            first = graphs(first_images)
        with torch.cuda.stream(side):
            second = graphs(second_images)
            side_done.record()
        time.sleep(0.05)
        # The side replay shares the pool, so it must wait for the forward one.
        self.assertFalse(side_done.query())
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(first, expected_first))
        self.assertTrue(torch.equal(second, expected_second))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestRealVisionEncoderGraphs(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _vision_model()

    def setUp(self):
        self.model._vision_graphs = None

    def _precompile(self, *, is_cuda=True, disabled=False):
        with (
            patch.object(unlimited_ocr_v2, "is_cuda", return_value=is_cuda),
            patch.object(
                unlimited_ocr_v2, "cuda_graph_fully_disabled", return_value=disabled
            ),
        ):
            self.model.precompile_kernels_after_loading()
        return self.model._vision_graphs

    def _eager(self, images):
        with torch.no_grad():
            return self.model._encode_ocr1_features(images)

    def test_every_shape_is_captured_and_matches_eager(self):
        graphs = self._precompile()
        # A capture that failed would be missing here and run eagerly.
        self.assertEqual(len(graphs.graphs), len(VIEW_SIZES) * MAX_BATCH)
        for size in VIEW_SIZES:
            for batch in (1, 3, MAX_BATCH):
                with self.subTest(size=size, batch=batch):
                    images = _views(batch, size)
                    self.assertTrue(torch.equal(graphs(images), self._eager(images)))

    def test_a_weight_reload_recaptures(self):
        graphs = self._precompile()
        images = _views(2, 640)
        before = graphs(images)
        self.model.load_weights(
            [(f"model.{n}", p * 0.5) for n, p in self.model.named_parameters()]
        )
        self.assertEqual(graphs.graphs, {})
        expected = self._eager(images)
        self.assertFalse(torch.equal(expected, before))
        self.assertTrue(torch.equal(graphs(images), expected))
        self.assertEqual(len(graphs.graphs), len(VIEW_SIZES) * MAX_BATCH)

    def test_no_graphs_on_rocm_or_with_cuda_graph_disabled(self):
        self.assertIsNone(self._precompile(is_cuda=False))
        self.assertIsNone(self._precompile(disabled=True))


if __name__ == "__main__":
    unittest.main()
