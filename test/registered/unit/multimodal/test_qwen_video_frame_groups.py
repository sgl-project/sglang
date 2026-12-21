"""Regression tests for Qwen video frame-group encoding declarations.

Qwen3.5 / Qwen3.5-MoE and Qwen3-VL-MoE share the Qwen3VLMoeVisionModel used by
Qwen3-VL, whose vision attention, position embedding and rotary are per temporal
patch. A long video can therefore be encoded one temporal patch per frame group
instead of one oversized ViT forward. The schedule planner reads the declaration
from the encoder's own class, so each validated subclass has to opt in itself.
"""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_schedule import (
    PerImageRequestInfo,
    _plan_frame_groups,
    _video_frame_group_temporal_patches,
)
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_QWEN_VIDEO_FRAME_GROUP_MODELS = (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)


def _bound_encoder(model_cls):
    encoder = object.__new__(model_cls)
    encoder.video_embedding_bytes_per_token = lambda: 4

    def encode(self, items):
        return None

    return types.MethodType(encode, encoder)


def _long_video_request():
    t, h, w = 6, 2, 3
    rows, tokens = h * w, t * h * w
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        hash=1,
        feature=torch.zeros((tokens, 8)),
        offsets=[(i * rows, (i + 1) * rows - 1) for i in range(t)],
    )
    item.model_specific_data["video_grid_thw"] = torch.tensor([[t, h, w]])
    return PerImageRequestInfo(
        req_idx=0,
        items=[item],
        items_offset=[(0, tokens)],
        extend_prefix_len=0,
        extend_seq_len=tokens,
    )


class TestQwenVideoFrameGroups(CustomTestCase):
    def test_declared_on_validated_qwen_families(self):
        for cls in _QWEN_VIDEO_FRAME_GROUP_MODELS:
            with self.subTest(model=cls.__name__):
                self.assertEqual(
                    cls.__dict__.get("video_frame_group_temporal_patches"), 1
                )
                self.assertEqual(
                    _video_frame_group_temporal_patches(_bound_encoder(cls)), 1
                )

    def test_plan_encodes_qwen_long_video_by_frame_group(self):
        for cls in _QWEN_VIDEO_FRAME_GROUP_MODELS:
            with (
                self.subTest(model=cls.__name__),
                patch.object(
                    mm_schedule, "embedding_cache", SimpleNamespace(max_size=0)
                ),
                mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
            ):
                plan = _plan_frame_groups(
                    _bound_encoder(cls), _long_video_request(), None
                )
                self.assertIsNotNone(plan)
                self.assertEqual(plan.temporal_patches_per_group, 1)
                self.assertEqual(plan.split, [True])

    def test_undeclared_subclass_keeps_whole_video_path(self):
        class _UnvalidatedQwen(Qwen3VLForConditionalGeneration):
            pass

        self.assertIsNone(
            _video_frame_group_temporal_patches(_bound_encoder(_UnvalidatedQwen))
        )


if __name__ == "__main__":
    unittest.main()
