"""Unlimited-OCR v2 vision CUDA graphs replay the eager encoder exactly."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.deepseek_ocr import MlpProjectorConfig
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.models import unlimited_ocr_v2
from sglang.srt.models.unlimited_ocr_v2 import UnlimitedOCRV2ForCausalLM
from sglang.srt.models.unlimited_ocr_v2_support.vision_graph import VIEW_SIZES
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

MAX_BATCH = 8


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
    def setUp(self):
        self.model = _vision_model()
        with patch.object(
            unlimited_ocr_v2, "cuda_graph_fully_disabled", return_value=False
        ):
            self.model.precompile_kernels_after_loading()

    def _eager(self, images):
        with torch.no_grad():
            return self.model._encode_ocr1_features(images)

    def _assert_replays_match_eager(self):
        graphs = self.model._vision_graphs
        self.assertEqual(len(graphs.graphs), len(VIEW_SIZES) * MAX_BATCH)
        for size in VIEW_SIZES:
            for batch in range(1, MAX_BATCH + 1):
                with self.subTest(size=size, batch=batch):
                    images = _views(batch, size)
                    self.assertTrue(torch.equal(graphs(images), self._eager(images)))

    def test_real_encoder_replays_match_eager_for_every_shape(self):
        self._assert_replays_match_eager()

    def test_weight_updates_recapture_the_graphs(self):
        images = _views(2, 640)

        def halved(part=""):
            params = self.model.named_parameters()
            return [(n, p * 0.5) for n, p in params if part in n]

        before = self.model._vision_graphs(images)
        self.model.load_weights([(f"model.{n}", p) for n, p in halved()])
        self._assert_replays_match_eager()
        reloaded = self.model._vision_graphs(images)
        self.assertFalse(torch.equal(reloaded, before))
        # A direct update bypasses load_weights.
        _model_load_weights_direct(self.model, halved("rel_pos"))
        self._assert_replays_match_eager()
        self.assertFalse(torch.equal(self.model._vision_graphs(images), reloaded))

    def test_replay_on_another_stream_waits_for_the_previous_replay(self):
        graphs = self.model._vision_graphs
        first_images, second_images = _views(2, 640), _views(2, 640)
        expected_first = self._eager(first_images)
        expected_second = self._eager(second_images)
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


if __name__ == "__main__":
    unittest.main()
