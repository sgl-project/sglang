"""Geometry and vision batch regression coverage for Nemotron Parse."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.nemotron_parse import (
    NemotronParseVision,
    content_normalized_positions,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestParsePositions(CustomTestCase):
    def test_partial_patches_and_padding_use_content_coordinates(self):
        field = torch.tensor([[[0.0], [10.0], [100.0], [110.0]]])
        positions = content_normalized_positions(field, (32, 64), (24, 24), 16)
        expected = torch.tensor(
            [
                [
                    [55 / 3],
                    [80 / 3],
                    [80 / 3],
                    [80 / 3],
                    [305 / 3],
                    [110.0],
                    [110.0],
                    [110.0],
                ]
            ]
        )
        torch.testing.assert_close(positions, expected)

    def test_single_patch_axis_uses_area_average(self):
        field = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)
        actual = content_normalized_positions(field, (16, 64), (16, 32), 16)
        expected = torch.tensor([[[6.5], [8.5], [8.5], [8.5]]])
        torch.testing.assert_close(actual, expected)

    def test_complete_grid_keeps_axis_order_and_dtype(self):
        field = torch.arange(8, dtype=torch.bfloat16).reshape(1, 4, 2)
        actual = content_normalized_positions(field, (32, 32), (32, 32), 16)
        torch.testing.assert_close(actual, field)


class TestParseVisionBatch(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", mm_attention_backend="sdpa"),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=0),
        )
        self.config = SimpleNamespace(
            encoder=SimpleNamespace(
                args={"model": "parse_test", "register_multiple": 2},
                patch_size=2,
                max_resolution=16,
            ),
            decoder=SimpleNamespace(d_model=4),
            vision_summary_dim=16,
        )
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.dict(
                "sglang.srt.configs.radio.VIT_TIMM_DIM_BY_NAME",
                {"parse_test": (8, 1, 2, 16)},
            )
        )
        self.stack.enter_context(
            get_parallel().override(tp_group=None, attn_tp_group=None)
        )
        self.stack.enter_context(envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False))

    def test_rejects_vision_cuda_graphs(self):
        """Vision graphs discard the boundaries between packed pages."""
        with (
            patch("sglang.srt.models.internvl._is_cuda", True),
            envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_VIT_ENABLE_CUDA_GRAPH"),
        ):
            NemotronParseVision(self.config)

    def test_sdpa_variable_size_pages_match_separate_encoding(self):
        vision = NemotronParseVision(self.config).eval()
        generator = torch.Generator().manual_seed(123)
        for parameter in vision.parameters():
            with torch.no_grad():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.randn(height * width // 4, 12, generator=generator),
                model_specific_data={
                    "image_size": [height, width],
                    "content_size": [height - 1, width - 1],
                },
            )
            for height, width in ((8, 8), (16, 8))
        ]
        with torch.inference_mode():
            actual = vision(items)
            expected = torch.cat([vision([item]) for item in items])
        self.assertEqual(actual.shape, (14, 4))
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
