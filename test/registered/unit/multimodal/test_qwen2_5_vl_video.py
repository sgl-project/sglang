"""Qwen2.5-VL videos keep their real duration in the temporal M-RoPE positions.

The positions advance by tokens_per_second * second_per_grid_ts per frame pair, and
second_per_grid_ts is temporal_patch_size / (rate the frames were sampled at).
"""

import asyncio
import unittest
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
)

from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

_TOKENS = [
    "[UNK]",
    "[PAD]",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|im_end|>",
]
_IMAGE, _VIDEO, _START, _END = 2, 3, 4, 5
_TOKENS_PER_SECOND = 2
_PROMPT = "<|vision_start|><|video_pad|><|vision_end|><|im_end|>"


class _InMemoryVideo(VideoDecoderWrapper):
    def __init__(self, num_frames, fps):
        self._frames = torch.zeros(num_frames, 56, 84, 3, dtype=torch.uint8)
        self._fps = fps

    def __len__(self):
        return len(self._frames)

    @property
    def avg_fps(self):
        return self._fps

    def get_frames_as_tensor(self, indices):
        return self._frames[indices]


def _hf_processor():
    backend = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(_TOKENS)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="<|im_end|>",
        additional_special_tokens=_TOKENS[2:6],
    )
    size = {"shortest_edge": 56 * 56, "longest_edge": 112 * 112}
    return Qwen2_5_VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(size=size),
        video_processor=Qwen2VLVideoProcessor(size=size),
    )


class TestQwen25VLVideoPositions(CustomTestCase):
    def _process(self, video, video_config=None):
        """Return (second_per_grid_ts, temporal position of each frame pair)."""
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={"video": video_config} if video_config else {},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        config = SimpleNamespace(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            model_type="qwen2_5_vl",
            image_token_id=_IMAGE,
            video_token_id=_VIDEO,
            vision_start_token_id=_START,
            vision_end_token_id=_END,
            vision_config=SimpleNamespace(
                spatial_merge_size=2,
                temporal_patch_size=2,
                tokens_per_second=_TOKENS_PER_SECOND,
            ),
            to_dict=lambda: {"model_type": "qwen2_5_vl"},
        )
        processor = QwenVLImageProcessor(config, server_args, _hf_processor(), None)
        self.addCleanup(processor.shutdown)

        async def load_mm_data(**kwargs):
            return BaseMultiModalProcessorOutput(input_text=_PROMPT, videos=[video])

        processor.load_mm_data = load_mm_data
        output = asyncio.run(
            processor.process_mm_data_async(
                [],
                _PROMPT,
                SimpleNamespace(video_data=[video], audio_data=None, rid="r"),
            )
        )
        (item,) = output.mm_items
        frame_pairs, height, width = item.video_grid_thw.flatten().tolist()
        start, end = item.offsets[0]
        temporal = output.mrope_positions[0, start : end + 1]
        self.assertEqual(len(temporal), frame_pairs * height * width // 4)
        return (
            item.model_specific_data["second_per_grid_ts"],
            temporal[:: height * width // 4].tolist(),
        )

    def test_positions_span_the_duration_of_the_video(self):
        for name, video, video_config, seconds_per_pair in (
            # 12 s at the default 2 fps: 24 frames.
            ("default", _InMemoryVideo(120, fps=10.0), None, 1.0),
            # 1 s: at least 4 frames are taken, so they are 4 fps apart.
            ("short", _InMemoryVideo(30, fps=30.0), None, 0.5),
            # 60 s capped at 6 frames: 0.1 fps.
            ("capped", _InMemoryVideo(600, fps=10.0), {"max_frames": 6}, 20.0),
            ("fps", _InMemoryVideo(120, fps=10.0), {"fps": 1.0}, 2.0),
            # Frames without a video: the configured rate, 2 fps by default.
            ("frames", torch.zeros(8, 3, 56, 84, dtype=torch.uint8), None, 1.0),
            (
                "frames_fps",
                torch.zeros(8, 3, 56, 84, dtype=torch.uint8),
                {"fps": 0.5},
                4.0,
            ),
        ):
            with self.subTest(name):
                second_per_grid_ts, temporal = self._process(video, video_config)
                self.assertAlmostEqual(
                    float(second_per_grid_ts[0]), seconds_per_pair, places=4
                )
                step = int(seconds_per_pair * _TOKENS_PER_SECOND)
                self.assertGreater(len(temporal), 1)
                self.assertEqual(
                    [position - temporal[0] for position in temporal],
                    [step * index for index in range(len(temporal))],
                )


if __name__ == "__main__":
    unittest.main()
