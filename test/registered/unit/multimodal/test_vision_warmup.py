import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2VLImageProcessor

from sglang.srt.environ import envs
from sglang.srt.multimodal import vision_warmup
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

QWEN3_VL = SimpleNamespace(
    patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3
)
QWEN2_5_VL = SimpleNamespace(
    patch_size=14, temporal_patch_size=2, spatial_merge_size=2, in_channels=3
)
GLM5_NEXT = SimpleNamespace(
    patch_size=14, temporal_patch_size=2, spatial_merge_size=2, in_channels=3
)
# Bounds from Qwen3-VL's preprocessor_config.json.
QWEN3_VL_SIZE = {"shortest_edge": 65536, "longest_edge": 16777216}


def _items(vision_config, num_images: int):
    return vision_warmup.qwen_vl_warmup_items(
        vision_config=vision_config,
        num_images=num_images,
        device=torch.device("cpu"),
    )


class TestQwenVLWarmupItems(CustomTestCase):
    def test_qwen3_warmup_with_text_only_model_config(self):
        from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration

        model = SimpleNamespace(
            config=SimpleNamespace(),
            vision_config=QWEN3_VL,
            visual=SimpleNamespace(device=torch.device("cpu")),
            pp_group=SimpleNamespace(is_first_rank=True),
        )
        items = Qwen3VLForConditionalGeneration.vision_warmup_items(model, num_images=2)
        self.assertEqual(len(items), 2)
        for item in items:
            self.assertEqual(item.feature.shape, (256, 1536))
            self.assertEqual(item.image_grid_thw.tolist(), [[1, 16, 16]])

    def test_glm5_next_warmup_reads_the_multimodal_vision_config(self):
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        model = SimpleNamespace(
            config=SimpleNamespace(),
            mm_config=SimpleNamespace(vision_config=GLM5_NEXT),
            visual=SimpleNamespace(device=torch.device("cpu")),
            pp_group=SimpleNamespace(is_first_rank=True),
        )
        items = Glm5NextForConditionalGeneration.vision_warmup_items(
            model, num_images=2
        )
        self.assertEqual(len(items), 2)
        for item in items:
            self.assertEqual(item.feature.shape, (256, 1176))
            self.assertEqual(item.image_grid_thw.tolist(), [[1, 16, 16]])

    def test_items_match_the_processor_output(self):
        # Qwen3-VL at 32x32 is the image the HTTP startup warmup sends.
        for name, config, side, kwargs in (
            ("qwen3_vl", QWEN3_VL, 32, {"size": QWEN3_VL_SIZE}),
            ("qwen2_5_vl", QWEN2_5_VL, 224, {}),
        ):
            with self.subTest(name):
                processor = Qwen2VLImageProcessor(
                    patch_size=config.patch_size,
                    temporal_patch_size=config.temporal_patch_size,
                    merge_size=config.spatial_merge_size,
                    **kwargs,
                )
                image = Image.fromarray(np.zeros((side, side, 3), dtype=np.uint8))
                out = processor(images=[image], return_tensors="pt")
                items = _items(config, num_images=2)
                self.assertEqual(len(items), 2)
                for item in items:
                    self.assertEqual(item.modality, Modality.IMAGE)
                    self.assertEqual(item.feature.shape, out["pixel_values"].shape)
                    self.assertEqual(item.feature.dtype, out["pixel_values"].dtype)
                    self.assertEqual(
                        item.image_grid_thw.tolist(), out["image_grid_thw"].tolist()
                    )


class _Model:
    use_data_parallel = False

    def __init__(self, *, has_tower: bool = True):
        self.has_tower = has_tower
        self.calls = []

    def vision_warmup_items(self, *, num_images: int):
        return _items(QWEN3_VL, num_images) if self.has_tower else []

    def get_image_feature(self, items):
        self.calls.append(len(items))


class _DataParallelModel(_Model):
    use_data_parallel = True


class _TextModel:
    calls = []

    def get_image_feature(self, items):
        raise AssertionError("a model without warmup items must not be called")


class TestWarmupVisionEncoder(CustomTestCase):
    def _calls(self, model, *, attn_tp_size=4, num_dp_ranks=1, skip=False):
        parallel = SimpleNamespace(attn_tp_size=attn_tp_size, num_dp_ranks=num_dp_ranks)
        serving = SimpleNamespace(skip_server_warmup=skip)
        with (
            mock.patch.object(vision_warmup, "get_parallel", return_value=parallel),
            mock.patch.object(vision_warmup, "get_serving", return_value=serving),
        ):
            vision_warmup.warmup_vision_encoder(model)
        return model.calls

    def test_one_image_per_rank_the_http_warmup_misses(self):
        self.assertEqual(self._calls(_DataParallelModel()), [4])
        self.assertEqual(self._calls(_Model(), num_dp_ranks=2), [1])

    def test_no_call_when_the_http_warmup_covers_every_rank(self):
        # Warming here too would only delay startup.
        self.assertEqual(self._calls(_Model()), [])
        self.assertEqual(self._calls(_DataParallelModel(), attn_tp_size=1), [])
        self.assertEqual(self._calls(_DataParallelModel(), skip=True), [])
        with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
            self.assertEqual(self._calls(_DataParallelModel()), [])

    def test_no_call_for_a_model_or_rank_without_warmup_items(self):
        self.assertEqual(self._calls(_TextModel(), num_dp_ranks=2), [])
        self.assertEqual(self._calls(_DataParallelModel(has_tower=False)), [])


if __name__ == "__main__":
    unittest.main()
