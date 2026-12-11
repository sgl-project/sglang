"""Image expansion must preserve caller text IDs, media offsets and grid positions."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.qwen_image_token_layout import (
    collapse_image_spans,
    partition_image_offsets,
    rebuild_image_token_layout,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

START, IMAGE, END = 200, 201, 202


def processor():
    proc = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
    proc.model_type = "qwen3_5"
    proc.preserve_processor_input_ids = True
    proc.IM_START_TOKEN_ID = START
    proc.IM_END_TOKEN_ID = END
    proc.IM_TOKEN_ID = IMAGE
    proc.VIDEO_TOKEN_ID = 301
    proc.mm_tokens = SimpleNamespace(
        image_token_id=IMAGE, video_token_id=301, audio_token_id=None
    )
    proc._spatial_merge_size = 2
    proc.vision_start_token_id = START
    proc.vision_end_token_id = END
    proc._tokens_per_second = None
    proc.hf_config = SimpleNamespace(model_type="qwen3_5")
    proc.video_config = {}
    return proc


def collapse(ids, count):
    return collapse_image_spans(
        token_ids=ids,
        image_token_id=IMAGE,
        vision_start_token_id=START,
        vision_end_token_id=END,
        image_count=count,
    )


def rebuild(proc, ids, grids, build=None):
    return rebuild_image_token_layout(
        build_input_ids=proc.build_input_ids if build is None else build,
        original_ids=ids,
        image_grid_thw=torch.tensor(grids),
        image_token_id=IMAGE,
        vision_start_token_id=START,
        vision_end_token_id=END,
    )


class TestPretokenizedImageLayout(CustomTestCase):
    def test_expanded_images_roundtrip_with_text_ids_and_order_unchanged(self):
        proc = processor()
        canonical = [11, 12, START, IMAGE, END, 13, START, IMAGE, END, 14]
        for first, second in [(1, 2), (2, 4), (4, 1)]:
            with self.subTest(first=first, second=second):
                grids = [[1, 2, 2 * first], [1, 2, 2 * second]]
                expanded, offsets = rebuild(proc, canonical, grids)
                expected = (
                    [11, 12, START]
                    + [IMAGE] * first
                    + [END, 13, START]
                    + [IMAGE] * second
                    + [END, 14]
                )
                self.assertEqual(expanded, expected)
                self.assertEqual(
                    offsets, [(3, 2 + first), (6 + first, 5 + first + second)]
                )
                self.assertEqual(collapse(expanded, 2), canonical)
                self.assertEqual(
                    canonical, [11, 12, START, IMAGE, END, 13, START, IMAGE, END, 14]
                )

    def test_unclosed_and_missing_image_spans_are_refused(self):
        for ids, count in [
            ([START, IMAGE], 1),
            ([START, IMAGE, 11, END], 1),
            ([11, 12], 1),
            ([START, IMAGE, END], 2),
            ([11, IMAGE, START, IMAGE, END], 1),
        ]:
            with self.subTest(ids=ids, count=count), self.assertRaises(ValueError):
                collapse(ids, count)

    def test_native_builder_cannot_change_a_non_image_token(self):
        def drifted(*, prompt, img_grid_thw):
            return [999, START, IMAGE, IMAGE, END, 12], [(2, 3)], [Modality.IMAGE]

        with self.assertRaisesRegex(ValueError, "non-image token"):
            rebuild(
                processor(), [11, START, IMAGE, END, 12], [[1, 2, 4]], build=drifted
            )

    def test_bad_or_incomplete_native_offsets_are_refused(self):
        expanded = [11, START, IMAGE, IMAGE, END, 12]
        for offsets in [[], [(1, 3)], [(2, 4)], [(3, 2)], [(2, 30)]]:
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                rebuild(
                    processor(),
                    [11, START, IMAGE, END, 12],
                    [[1, 2, 4]],
                    build=lambda **_: (expanded, offsets, [Modality.IMAGE]),
                )

    def test_grouped_items_keep_every_image_offset(self):
        offsets = [(2, 3), (7, 10), (15, 16)]
        self.assertEqual(
            partition_image_offsets(offsets=offsets, item_image_counts=[2, 1]),
            [offsets[:2], offsets[2:]],
        )
        for counts in [[1], [4], [0, 3], [-1, 4]]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                partition_image_offsets(offsets=offsets, item_image_counts=counts)
        self.assertEqual(offsets, [(2, 3), (7, 10), (15, 16)])


class TestQwenPretokenizedImageProcessing(CustomTestCase):
    def test_artifact_prompt_accepts_an_expanded_image_without_retokenizing(self):
        """An expanded image run must not be interpreted as several distinct images."""
        proc = processor()
        prompt = [11, 12, START, IMAGE, IMAGE, END, 13]
        ids, offsets, positions, _ = proc._build_image_prompt_template(
            prompt, ((1, 2, 4),)
        )
        self.assertEqual(ids, tuple(prompt))
        self.assertEqual(offsets, ((3, 4),))
        self.assertEqual(positions.shape, (3, len(prompt)))
        self.assertEqual(prompt, [11, 12, START, IMAGE, IMAGE, END, 13])

    def test_uncached_hf_drift_rebuilds_tokens_offsets_padding_and_mrope(self):
        """An HF retokenization of equal length must not reuse incompatible IDs or cached positions."""
        proc = processor()
        original = [11, 12, START, IMAGE, END, 13]
        grid = torch.tensor([[1, 2, 4]])
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.ones(2, 3),
            pad_value=1_000_007,
            offsets=[(2, 3)],
            model_specific_data={"image_grid_thw": grid},
        )
        hf_ret = {
            "image_grid_thw": grid,
            "padded_input_ids": [999] * 6,
            "mrope_positions": torch.full((3, 1, 6), 999),
            "mrope_position_delta": torch.tensor([[999]]),
        }

        async def load(*, prompt, **_):
            return SimpleNamespace(
                input_text="decoded prompt", input_ids=list(prompt), videos=[]
            )

        with (
            patch.object(proc, "load_mm_data", load),
            patch.object(
                proc,
                "process_and_combine_mm_data_async",
                AsyncMock(
                    return_value=(
                        [item],
                        torch.tensor([111, START, IMAGE, IMAGE, END, 113]),
                        hf_ret,
                    )
                ),
            ),
            patch.object(proc, "_mark_cuda_ipc_features_for_deferred_reconstruction"),
        ):
            result = asyncio.run(
                proc._process_mm_data_uncached(
                    image_data=["loaded separately"],
                    input_text=original,
                    request_obj=SimpleNamespace(
                        video_data=None, audio_data=None, rid="image-replay"
                    ),
                )
            )
        expected = [11, 12, START, IMAGE, IMAGE, END, 13]
        self.assertEqual(result.input_ids, expected)
        self.assertEqual(item.offsets, [(3, 4)])
        self.assertEqual(len(result.padded_input_ids), len(expected))
        self.assertEqual(
            [result.padded_input_ids[i] for i in [0, 1, 2, 5, 6]],
            [11, 12, START, END, 13],
        )
        torch.testing.assert_close(
            result.mrope_positions,
            torch.tensor(
                [
                    [0, 1, 2, 3, 3, 5, 6],
                    [0, 1, 2, 3, 3, 5, 6],
                    [0, 1, 2, 3, 4, 5, 6],
                ]
            ),
        )
        self.assertEqual(original, [11, 12, START, IMAGE, END, 13])


if __name__ == "__main__":
    unittest.main()
