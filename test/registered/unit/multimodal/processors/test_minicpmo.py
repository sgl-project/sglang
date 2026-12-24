"""Unit tests for MiniCPM-o multimodal processor expansion and pad scoping."""

import asyncio
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.minicpmo import MiniCPMOMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _ProcessorHarness:
    """Bare attribute holder for the MiniCPM-o processor's pure prompt helpers."""

    _IMAGE_MARKER = MiniCPMOMultimodalProcessor._IMAGE_MARKER
    _PAD_TOKEN = MiniCPMOMultimodalProcessor._PAD_TOKEN
    image_token = "<|image_pad|>"
    video_token = "<|video_pad|>"
    image_start_token = "<image>"
    image_end_token = "</image>"
    slice_start_token = "<slice>"
    slice_end_token = "</slice>"
    image_id_start_token = "<image_id>"
    image_id_end_token = "</image_id>"
    image_start_id = 10
    image_end_id = 11
    slice_start_id = 12
    slice_end_id = 13
    use_image_id = True

    _expand_frame = MiniCPMOMultimodalProcessor._expand_frame
    _expand_media = MiniCPMOMultimodalProcessor._expand_media
    _splice_expansions = MiniCPMOMultimodalProcessor._splice_expansions
    _find_pad_runs = MiniCPMOMultimodalProcessor._find_pad_runs
    get_mm_items_offset_by_pair = staticmethod(
        BaseMultimodalProcessor.get_mm_items_offset_by_pair
    )


class TestMiniCPMOProcessorExpansion(unittest.TestCase):
    def test_expand_frame_emits_thumbnail_and_slice_pad_spans(self):
        proc = _ProcessorHarness()
        out = proc._expand_frame([[4, 4], [2, 2]], grid=[1, 2], pad_divisor=4)
        self.assertEqual(
            out,
            "<image>"
            + "<unk>" * 4
            + "</image>"
            + "<slice>"
            + "<unk>"
            + "</slice>"
            + "<slice>"
            + "<unk>"
            + "</slice>",
        )

    def test_expand_media_prefixes_image_id(self):
        proc = _ProcessorHarness()
        out = proc._expand_media(3, [([[4, 4]], [])], pad_divisor=4)
        self.assertEqual(
            out, "<image_id>3</image_id><image>" + "<unk>" * 4 + "</image>"
        )

    def test_splice_replaces_bare_image_pad_marker(self):
        """A raw prompt with bare <|image_pad|> must splice like the full marker."""
        proc = _ProcessorHarness()
        bare = "before<|image_pad|>after"
        self.assertEqual(
            proc._splice_expansions(bare, ["<image>X</image>"], []),
            "before<image>X</image>after",
        )

    def test_splice_handles_both_marker_forms_in_order(self):
        proc = _ProcessorHarness()
        prompt = "a<|image_pad|>b<|vision_start|><|image_pad|><|vision_end|>c"
        spliced = proc._splice_expansions(prompt, ["X", "Y"], [])
        self.assertEqual(spliced, "aXbYc")

    def test_pad_runs_ignore_literal_unk_outside_image_bounds(self):
        """Literal <unk> tokens in text must not be counted as image pads."""
        proc = _ProcessorHarness()
        input_ids = torch.tensor(
            [1, 10, 0, 0, 11, 7, 0, 0, 12, 0, 13, 1, 0, 0], dtype=torch.long
        )
        self.assertEqual(proc._find_pad_runs(input_ids, 0), [(2, 3), (9, 9)])

    def test_process_mm_data_async_rejects_video_input(self):
        proc = _ProcessorHarness()
        with self.assertRaisesRegex(ValueError, "video input is not supported"):
            asyncio.run(
                MiniCPMOMultimodalProcessor.process_mm_data_async(
                    proc,
                    [],
                    [],
                    "prompt",
                    SimpleNamespace(video_data=[b"video"]),
                )
            )

    def test_process_mm_data_async_rejects_audio_input(self):
        proc = _ProcessorHarness()
        with self.assertRaisesRegex(ValueError, "audio input is not supported"):
            asyncio.run(
                MiniCPMOMultimodalProcessor.process_mm_data_async(
                    proc,
                    [],
                    [b"audio"],
                    "prompt",
                    SimpleNamespace(),
                )
            )


if __name__ == "__main__":
    unittest.main()
