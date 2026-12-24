"""Unlimited-OCR v2 vision CUDA graphs replay the eager encoder exactly."""

import time
import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.models.unlimited_ocr_v2_support.vision_graph import VisionGraphs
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


def _views(batch: int, size: int) -> torch.Tensor:
    return torch.randn(batch, 3, size, size, device="cuda").bfloat16()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestUnlimitedOcrV2VisionGraphs(CustomTestCase):
    def test_replay_matches_eager_for_each_batch_and_view_size(self):
        encoder = _encoder()
        graphs = VisionGraphs(encoder, MAX_BATCH)
        for size in (640, 1024):
            for batch in range(1, MAX_BATCH + 1):
                images = _views(batch, size)
                self.assertTrue(torch.equal(graphs(images), encoder(images)))
                # A second batch of the same shape replays the captured graph.
                again = _views(batch, size)
                self.assertTrue(torch.equal(graphs(again), encoder(again)))
        self.assertEqual(len(graphs.graphs), 2 * MAX_BATCH)

    def test_outputs_do_not_alias_the_graph_pool(self):
        encoder = _encoder()
        graphs = VisionGraphs(encoder, MAX_BATCH)
        first = graphs(_views(2, 640))
        kept = first.clone()
        graphs(_views(2, 640))
        graphs(_views(1, 1024))
        self.assertTrue(torch.equal(first, kept))

    def test_other_shapes_run_eagerly(self):
        encoder = _encoder()
        graphs = VisionGraphs(encoder, MAX_BATCH)
        for images in (_views(1, 512), _views(MAX_BATCH + 1, 640)):
            calls = encoder.eager_calls
            out = graphs(images)
            self.assertEqual(encoder.eager_calls, calls + 1)
            self.assertTrue(torch.equal(out, encoder(images)))
        self.assertEqual(graphs.graphs, {})

    def test_switch_off_runs_eagerly(self):
        encoder = _encoder()
        with envs.SGLANG_ENABLE_UOCR_VISION_GRAPHS.override(False):
            graphs = VisionGraphs(encoder, MAX_BATCH)
        images = _views(2, 640)
        self.assertTrue(torch.equal(graphs(images), encoder(images)))
        self.assertEqual(graphs.graphs, {})

    def test_replay_on_another_stream_waits_for_the_previous_replay(self):
        encoder = _encoder()
        graphs = VisionGraphs(encoder, MAX_BATCH)
        first_images, second_images = _views(2, 640), _views(2, 640)
        expected_first, expected_second = encoder(first_images), encoder(second_images)
        graphs(first_images)  # capture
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
