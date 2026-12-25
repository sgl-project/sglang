"""OCR-2 vision CUDA graphs replay the eager per-image encode exactly."""

import unittest

import torch

from sglang.srt.configs.deepseek_ocr import MAX_CROPS, MIN_CROPS
from sglang.srt.models.deepseek_ocr import (
    BASE_SIZE_PX,
    CROP_SIZE_PX,
    _OCR2VisionGraphs,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

HIDDEN = 16


class _FakeOCR2Model(torch.nn.Module):
    """Stands in for DeepseekOCRForCausalLM: one strided conv per view, as SAM."""

    def __init__(self):
        super().__init__()
        self.patch = torch.nn.Conv2d(3, HIDDEN, kernel_size=64, stride=64)
        self.norm = torch.nn.LayerNorm(HIDDEN)
        self.view_seperator = torch.nn.Parameter(torch.randn(HIDDEN))
        self.eager_calls = 0

    def _features(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.norm(self.patch(pixels).flatten(2).transpose(1, 2)).flatten(0, 1)

    def _encode_ocr2_image(self, image_ori, patches):
        self.eager_calls += 1
        global_features = self._features(image_ori)
        if patches is not None:
            return torch.cat(
                [self._features(patches), global_features, self.view_seperator[None]]
            )
        return torch.cat([global_features, self.view_seperator[None]])


def _model() -> _FakeOCR2Model:
    torch.manual_seed(20261223)
    return _FakeOCR2Model().cuda().to(torch.bfloat16)


def _views(n_crops: int):
    image = torch.randn(1, 3, BASE_SIZE_PX, BASE_SIZE_PX, device="cuda").bfloat16()
    if n_crops == 0:
        return image, None
    crops = torch.randn(n_crops, 3, CROP_SIZE_PX, CROP_SIZE_PX, device="cuda")
    return image, crops.bfloat16()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestOCR2VisionGraphs(CustomTestCase):
    def test_replay_matches_eager_for_every_crop_count(self):
        model = _model()
        graphs = _OCR2VisionGraphs(model)
        for n_crops in [0, *range(MIN_CROPS, MAX_CROPS + 1)]:
            image, crops = _views(n_crops)
            expected = model._encode_ocr2_image(image, crops)
            self.assertTrue(torch.equal(graphs.encode(image, crops), expected))
        self.assertEqual(sorted(graphs.graphs), [0, *range(MIN_CROPS, MAX_CROPS + 1)])

    def test_outputs_do_not_alias_the_graph_buffer(self):
        model = _model()
        graphs = _OCR2VisionGraphs(model)
        first_image, _ = _views(0)
        first = graphs.encode(first_image, None)
        kept = first.clone()
        graphs.encode(_views(0)[0], None)
        self.assertTrue(torch.equal(first, kept))

    def test_other_shapes_run_eagerly(self):
        model = _model()
        graphs = _OCR2VisionGraphs(model)
        image = torch.randn(1, 3, 640, 640, device="cuda").bfloat16()
        calls = model.eager_calls
        out = graphs.encode(image, None)
        self.assertEqual(model.eager_calls, calls + 1)
        self.assertEqual(graphs.graphs, {})
        self.assertTrue(torch.equal(out, model._encode_ocr2_image(image, None)))


if __name__ == "__main__":
    unittest.main()
