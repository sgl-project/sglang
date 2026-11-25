"""Unit tests for the Nano Nemotron VL processor."""

import asyncio
import re
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from sglang.srt.multimodal.evs import EVSProcessor
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.nano_nemotron_vl import (
    NanoNemotronVLImageProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestNanoNemotronVLProcessor(CustomTestCase):
    def _tokenized_processor(self):
        processor = object.__new__(NanoNemotronVLImageProcessor)
        tokenizer = Mock()
        tokenizer.convert_ids_to_tokens.side_effect = {
            0: "<unk>",
            18: "<image>",
            19: "<img>",
            20: "</img>",
        }.get
        tokenizer.decode.return_value = "<img><image><image></img>"
        tokenizer.encode.return_value = [19, 18, 18, 20]
        processor.__dict__.update(
            tokenizer=tokenizer,
            IMG_CONTEXT_TOKEN="<image>",
            IMG_START_TOKEN="<img>",
            IMG_END_TOKEN="</img>",
            VIDEO_CONTEXT_TOKEN="<video>",
            AUDIO_CONTEXT_TOKEN="<audio>",
            img_start_token_id=19,
            img_end_token_id=20,
            PLACEHOLDER_ID=0,
            audio_extractor=None,
            video_temporal_patch_size=1,
            num_image_token=4,
            dynamic_resolution=True,
            max_model_len=128,
            patch_size=16,
            downsample_ratio=0.5,
            min_num_patches=1,
            max_num_patches=4,
            norm_mean=(0.5, 0.5, 0.5),
            norm_std=(0.5, 0.5, 0.5),
            mm_tokens=SimpleNamespace(
                image_token_id=18, video_token_id=0, audio_token_id=None
            ),
            evs=SimpleNamespace(
                static_size_data_items=lambda **kwargs: (lambda **kwargs: [], [])
            ),
            load_mm_data=AsyncMock(
                return_value=SimpleNamespace(
                    images=[SimpleNamespace(width=32, height=32)] * 2,
                    videos=[],
                    audios=[],
                )
            ),
        )
        return processor

    def test_video_marker_cleanup_preserves_text_unknown_ids(self):
        processor = self._tokenized_processor()
        processor.PLACEHOLDER = "<unk>"
        processor.video_target_num_patches = 0
        processor.mm_tokens.video_token_id = 21
        processor.tokenizer.convert_ids_to_tokens.side_effect = {
            0: "<unk>",
            18: "<image>",
            21: "<video>",
        }.get
        processor.tokenizer.decode.return_value = "<unk><video>text"
        processor.tokenizer.encode.return_value = [0, 18, 18, 18, 18, 20]
        processor.load_mm_data.return_value = SimpleNamespace(
            images=[], videos=[object()], audios=[]
        )
        processor.parse_video = Mock(
            return_value=(torch.zeros(1, 2, 2, 3, dtype=torch.uint8).numpy(), [0.0])
        )
        processor.preprocess_image = Mock(return_value=torch.zeros(1, 3, 2, 2))
        processor.evs = object.__new__(EVSProcessor)
        processor.evs.evs_config = None

        result = asyncio.run(
            processor.process_mm_data_async(
                [], [], [0, 21, 7], SimpleNamespace(video_data=[object()])
            )
        )
        self.assertEqual(result.input_ids, [0, 19, 18, 18, 18, 18, 20, 7])
        self.assertEqual(result.mm_items[0].offsets, [(2, 5)])

    def test_tokenized_image_count_checked_before_loading(self):
        processor = self._tokenized_processor()
        with self.assertRaisesRegex(ValueError, "image placeholder count"):
            asyncio.run(
                processor.process_mm_data_async(
                    [object(), object()], [], [18], SimpleNamespace(video_data=[])
                )
            )
        processor.load_mm_data.assert_not_awaited()

    def test_visual_offsets_ignore_literal_boundaries_and_preserve_audio(self):
        model = object.__new__(NemotronH_Nano_VL_V2)
        for text, start in (
            ([5, 19, 18, 18, 20, 7, 20], 2),
            ([5, 19, 9, 19, 18, 18, 20, 7], 4),
            ([19, 4, 4, 20, 5, 19, 18, 18, 20], 6),
        ):
            with self.subTest(text=text):
                mm = SimpleNamespace(
                    mm_items=[
                        MultimodalDataItem(
                            modality=Modality.IMAGE,
                            offsets=[(start, start + 1)],
                            pad_value=1_000_001,
                        ),
                        MultimodalDataItem(
                            modality=Modality.AUDIO,
                            offsets=[(len(text) + 1, len(text) + 2)],
                            pad_value=1_000_002,
                        ),
                    ],
                    data_offsets=[],
                    im_start_id=19,
                    im_end_id=20,
                    im_token_id=18,
                    video_token_id=18,
                    audio_token_id=32,
                    audio_start_id=30,
                    audio_end_id=31,
                )
                padded = model.pad_input_ids(array("q", text + [30, 32, 32, 31]), mm)
                expected = text[:]
                expected[start : start + 2] = [1_000_001] * 2
                self.assertEqual(
                    list(padded), expected + [30, 1_000_002, 1_000_002, 31]
                )
                self.assertEqual(mm.data_offsets, [start - 1, len(text)])

    def test_text_prompt_expands_each_image_at_its_placeholder(self):
        """A text prompt with two images must not leave a bare <image> token behind."""
        processor = self._tokenized_processor()
        specials = {"<img>": 19, "<image>": 18, "</img>": 20}

        def tokenize(text, add_special_tokens, return_tensors=None):
            pieces = re.findall(r"</img>|<img>|<image>|.", text, re.S)
            ids = [specials.get(piece, 7) for piece in pieces]
            return {"input_ids": torch.tensor([ids]) if return_tensors else ids}

        processor.tokenizer.side_effect = tokenize
        module = "sglang.srt.multimodal.processors.nano_nemotron_vl"
        with (
            patch(
                f"{module}.compute_budgeted_image_sizes", return_value=[(32, 32, 2)] * 2
            ),
            patch(
                f"{module}.resize_image_to_pixels", return_value=torch.zeros(3, 32, 32)
            ),
        ):
            result = asyncio.run(
                processor.process_mm_data_async(
                    [object(), object()],
                    [],
                    "a<image>b<image>c",
                    SimpleNamespace(video_data=[]),
                )
            )
        self.assertEqual(result.input_ids, [7, 19, 18, 18, 20, 7, 19, 18, 18, 20, 7])


if __name__ == "__main__":
    unittest.main()
