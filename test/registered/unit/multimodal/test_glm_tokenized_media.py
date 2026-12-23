"""GLM-5-Next / GLM LoopLM token-space media processing unit tests.

No server, no GPU, no checkpoint download — pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import asyncio
import unittest
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import BatchFeature

from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import get_rope_index_glm4v
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.token_space_mm_process.models.glm4v import (
    Glm4vTokenSpaceProcessStrategy,
    Glm4vTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.processor import TokenSpaceProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
    serving_spec_for,
    strategy_for,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase

IMG_START = 154830
IMG_END = 154831
VID_START = 154832
VID_END = 154833
IMAGE = 154854
VIDEO = 154855


def _hf_config(arch="GlmLoopForConditionalGeneration", model_type="glm_loop"):
    return SimpleNamespace(
        architectures=[arch],
        model_type=model_type,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        image_start_token_id=IMG_START,
        image_end_token_id=IMG_END,
        video_start_token_id=VID_START,
        video_end_token_id=VID_END,
        vision_config=SimpleNamespace(spatial_merge_size=2, temporal_patch_size=2),
        to_dict=lambda: {"model_type": model_type},
    )


class _FakeTokenizer:
    init_kwargs = {}
    image_token = "<|image|>"
    video_token = "<|video|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1000 + ord(c) for c in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|image|>": IMAGE, "<|video|>": VIDEO}.get(token, -1)


class _FakeImageProcessor:
    def __call__(self, images, **kwargs):
        # Width determines grid_w (2 * width), height fixed at 2 -> width merged tokens per image.
        grids, patches = [], []
        for img in images:
            w, h = img.size
            grid_h, grid_w = 2 * h, 2 * w
            grids.append([1, grid_h, grid_w])
            patches.append(
                torch.full((grid_h * grid_w, 6), float(w), dtype=torch.float32)
            )
        return BatchFeature(
            {
                "pixel_values": torch.cat(patches, dim=0),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long),
            }
        )


class _FakeVideoProcessor:
    def __call__(self, videos, video_metadata=None, **kwargs):
        # Each video is 2 temporal grids of 2x2 spatial patches -> 1 merged token per frame.
        grids = torch.tensor([[2, 2, 2] for _ in videos], dtype=torch.long)
        patches = torch.ones((len(videos) * 8, 6), dtype=torch.float32)
        meta = [
            SimpleNamespace(fps=2.0, timestamps=[0.0, 0.5, 1.0, 1.5]) for _ in videos
        ]
        return BatchFeature(
            {
                "pixel_values_videos": patches,
                "video_grid_thw": grids,
                "video_metadata": meta,
            }
        )


class _FakeGlmProcessor:
    valid_processor_kwargs = object()

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.image_processor = _FakeImageProcessor()
        self.video_processor = _FakeVideoProcessor()

    @staticmethod
    def _merge_kwargs(*args, **kwargs):
        return {
            "text_kwargs": {"return_mm_token_type_ids": True},
            "images_kwargs": {},
            "videos_kwargs": {},
        }

    @staticmethod
    def create_mm_token_type_ids(input_ids_batch):
        out = []
        for ids in input_ids_batch:
            in_video = False
            row = []
            for tok in ids:
                if tok == VID_START:
                    in_video = True
                elif tok == VID_END:
                    in_video = False
                if tok == IMAGE:
                    row.append(2 if in_video else 1)
                else:
                    row.append(0)
            out.append(row)
        return out


class TestGlmTokenSpaceStrategy(CustomTestCase):
    def _core(self, arch="GlmLoopForConditionalGeneration"):
        return TokenSpaceProcessor.for_strategy(Glm4vTokenSpaceProcessStrategy)(
            _hf_config(arch=arch),
            _FakeGlmProcessor(),
            processor_config=MultimodalProcessorConfig(mm_processor_worker_num=1),
        )

    def test_registration_covers_glm_loop_and_glm5_next(self):
        register_token_space_models()
        from sglang.srt.multimodal.token_space_mm_process.models.glm5_next import (
            Glm5NextTokenSpaceProcessStrategy,
            Glm5NextTokenSpaceServingSpec,
        )

        cfg = _hf_config()
        self.assertIs(strategy_for(cfg), Glm4vTokenSpaceProcessStrategy)
        self.assertIs(serving_spec_for(cfg), Glm4vTokenSpaceServingSpec)
        cfg = _hf_config(
            arch="Glm5NextForConditionalGeneration", model_type="glm5_next"
        )
        self.assertIs(strategy_for(cfg), Glm5NextTokenSpaceProcessStrategy)
        self.assertIs(serving_spec_for(cfg), Glm5NextTokenSpaceServingSpec)

    def test_multi_image_expansion_spans_and_mrope_match_glm4v(self):
        core = self._core()
        self.addCleanup(core.shutdown)
        img_a = Image.new("RGB", (2, 1))  # 1*2*4 / 4 = 2 tokens
        img_b = Image.new("RGB", (3, 1))  # 1*2*6 / 4 = 3 tokens
        prompt_ids = [10, IMG_START, IMAGE, IMG_END, 20, IMG_START, IMAGE, IMG_END, 30]

        output = asyncio.run(
            core.process(
                image_data=[img_a, img_b],
                input_ids=prompt_ids,
                compute_mrope_positions=True,
            )
        )

        expected_ids = [
            10,
            IMG_START,
            IMAGE,
            IMAGE,
            IMG_END,
            20,
            IMG_START,
            IMAGE,
            IMAGE,
            IMAGE,
            IMG_END,
            30,
        ]
        self.assertEqual(output["input_ids"].tolist(), [expected_ids])
        self.assertEqual(output["mm_modalities"], [Modality.IMAGE, Modality.IMAGE])
        self.assertEqual(output["mm_spans"], [[(2, 4)], [(7, 10)]])
        self.assertEqual(output["pixel_values"].shape, (20, 6))
        self.assertEqual(output["image_grid_thw"].tolist(), [[1, 2, 4], [1, 2, 6]])
        self.assertEqual(
            output["mm_token_type_ids"].tolist(),
            [[0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0]],
        )

        expected_mrope, expected_delta = get_rope_index_glm4v(
            input_ids=output["input_ids"],
            hf_config=core.strategy.hf_config,
            image_grid_thw=output["image_grid_thw"],
            video_grid_thw=None,
            attention_mask=None,
        )
        self.assertTrue(
            torch.equal(output["mrope_positions"], expected_mrope.squeeze(1))
        )
        self.assertTrue(torch.equal(output["mrope_position_delta"], expected_delta))

    def test_already_expanded_prefix_rebuilds_features_and_spans(self):
        core = self._core()
        self.addCleanup(core.shutdown)
        img_a = Image.new("RGB", (2, 1))
        img_b = Image.new("RGB", (3, 1))
        expanded = [
            10,
            IMG_START,
            IMAGE,
            IMAGE,
            IMG_END,
            20,
            IMG_START,
            IMAGE,
            IMAGE,
            IMAGE,
            IMG_END,
            30,
        ]

        output = asyncio.run(
            core.process(
                image_data=[img_a, img_b],
                input_ids=expanded,
                mm_token_expansion_start_len=len(expanded),
                compute_mrope_positions=True,
            )
        )
        self.assertEqual(output["input_ids"].tolist(), [expanded])
        self.assertEqual(output["mm_spans"], [[(2, 4)], [(7, 10)]])

    def test_image_and_video_disambiguate_shared_image_token_id(self):
        core = self._core()
        self.addCleanup(core.shutdown)
        img = Image.new("RGB", (2, 1))  # 2 image tokens
        fake_frames = torch.zeros((4, 28, 28, 3), dtype=torch.uint8)
        prompt_ids = [10, IMG_START, IMAGE, IMG_END, 20, VID_START, VIDEO, VID_END, 30]

        output = asyncio.run(
            core.process(
                image_data=[img],
                video_data=[fake_frames],
                input_ids=prompt_ids,
                compute_mrope_positions=True,
            )
        )

        ids = output["input_ids"][0].tolist()
        self.assertEqual(output["mm_modalities"], [Modality.IMAGE, Modality.VIDEO])
        # Image has one contiguous span of 2 tokens; video has 2 frames of 1 token each.
        img_spans, vid_spans = output["mm_spans"]
        self.assertEqual(img_spans, [(2, 4)])
        self.assertEqual(len(vid_spans), 2)
        for start, end in vid_spans:
            self.assertEqual(end - start, 1)
            self.assertEqual(ids[start], IMAGE)
            self.assertGreater(start, ids.index(VID_START))
            self.assertLess(end, ids.index(VID_END))

    def test_text_only_mrope_accepts_python_list(self):
        core = self._core()
        self.addCleanup(core.shutdown)
        mrope, delta = core.strategy.compute_mrope_positions(
            {"input_ids": [1, 2, 3, 4]}
        )
        self.assertEqual(mrope.tolist(), [[0, 1, 2, 3]] * 3)
        self.assertEqual(delta.tolist(), [[0]])

    def test_serving_wrapper_packages_split_items_and_token_ids(self):
        reset_context()
        self.addCleanup(reset_context)
        register_token_space_models()
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        processor = get_mm_processor(
            _hf_config(), server_args, _FakeGlmProcessor(), None
        )
        self.addCleanup(processor.shutdown)
        self.assertIsInstance(processor, TokenSpaceSGLangProcessor)

        out = asyncio.run(
            processor.process_mm_data_async(
                image_data=[Image.new("RGB", (2, 1)), Image.new("RGB", (3, 1))],
                input_ids=[
                    10,
                    IMG_START,
                    IMAGE,
                    IMG_END,
                    20,
                    IMG_START,
                    IMAGE,
                    IMG_END,
                ],
            )
        )
        self.assertEqual(out.im_token_id, IMAGE)
        self.assertEqual(out.video_token_id, IMAGE)
        self.assertEqual([item.offsets for item in out.mm_items], [[(2, 3)], [(7, 9)]])
        self.assertEqual(out.mrope_positions.shape, (3, len(out.input_ids)))


if __name__ == "__main__":
    unittest.main()
