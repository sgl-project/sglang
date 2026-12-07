"""Processors must read loaded videos through VideoDecoderWrapper's API.

``load_video`` returns a ``VideoDecoderWrapper``. Ernie4.5-VL and NVILA still
called the decord reader API on it (``get_avg_fps``, ``get_batch``,
``asnumpy``), which the wrapper does not have, so every video request to those
models raised ``AttributeError``.
"""

import asyncio
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import torch
from transformers import Gemma4Processor, Gemma4VideoProcessor

from sglang.srt.multimodal.processors import ernie45_vl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.gemma4 import Gemma4SGLangProcessor
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _InMemoryVideo(VideoDecoderWrapper):
    """The wrapper's public API over in-memory NHWC uint8 frames."""

    def __init__(self, frames: np.ndarray, fps: float):
        self._frames = frames
        self._fps = fps

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, idx):
        return self._frames[idx]

    @property
    def avg_fps(self) -> float:
        return self._fps

    def get_frames_at(self, indices):
        return self._frames[indices]

    def get_frames_as_tensor(self, indices):
        return torch.from_numpy(self._frames[indices])


def _frames(num_frames: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (num_frames, height, width, 3), dtype=np.uint8)


class TestVideoDecoderWrapperCallers(CustomTestCase):
    def test_qwen_encoder_decodes_off_loop_in_input_order(self):
        """Frame decoding leaves the loop responsive and keeps metadata aligned."""
        from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
        from sglang.srt.multimodal import qwen_vl_media_processing

        async def run(executor):
            loop = asyncio.get_running_loop()
            loop_thread = threading.get_ident()

            class OffLoopVideo(_InMemoryVideo):
                def get_frames_as_tensor(reader, indices):
                    self.assertNotEqual(
                        threading.get_ident(),
                        loop_thread,
                        "decode ran on the event loop",
                    )
                    progressed = threading.Event()
                    loop.call_soon_threadsafe(progressed.set)
                    self.assertTrue(
                        progressed.wait(timeout=5), "event loop was blocked"
                    )
                    return super().get_frames_as_tensor(indices)

            def submit_readers(items, _modalities):
                futures = []
                for fps in items:
                    frames = np.full((2, 56, 56, 3), fps, dtype=np.uint8)
                    loaded = Future()
                    loaded.set_result(OffLoopVideo(frames, fps=float(fps)))
                    futures.append(loaded)
                return futures, None

            encoder = EncoderPreprocessor.__new__(EncoderPreprocessor)
            encoder.model_type = "qwen3_vl"
            encoder.vision_config = {
                "video": {"nframes": 2, "resized_height": 56, "resized_width": 56}
            }
            encoder.io_executor = executor
            encoder._submit_data_loading_tasks = submit_readers
            return await encoder._flatten_and_load_videos([4, 8])

        with (
            ThreadPoolExecutor(max_workers=2) as executor,
            patch.object(qwen_vl_media_processing, "is_cpu", return_value=True),
        ):
            videos, kwargs = asyncio.run(run(executor))

        self.assertEqual([int(frames[0, 0, 0, 0]) for frames in videos], [4, 8])
        self.assertEqual([item["fps"] for item in kwargs["video_metadata"]], [4, 8])
        self.assertFalse(kwargs["do_sample_frames"])

    def test_ernie45_vl_preprocess_video(self):
        video = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)

        # The CPU engine skips pinning, which needs an accelerator.
        with patch.object(ernie45_vl, "is_cpu", return_value=True):
            frames, metadata = asyncio.run(ernie45_vl.preprocess_video(video))

        num_frames, height, width, channels = frames.shape
        self.assertEqual((num_frames, channels), (16, 3))
        self.assertEqual((height % 28, width % 28), (0, 0))
        self.assertEqual(metadata["fps"], 8.0)
        self.assertEqual(metadata["total_num_frames"], 16)

    def test_gemma4_video_prompt_uses_source_timestamps(self):
        """Pre-sampling a video must not reset the clock used in the prompt."""
        video = _InMemoryVideo(_frames(300, 48, 48), fps=30.0)
        processor = Gemma4SGLangProcessor.__new__(Gemma4SGLangProcessor)
        processor._processor = Gemma4Processor.__new__(Gemma4Processor)
        processor._processor.video_processor = Gemma4VideoProcessor(num_frames=4)
        processor._processor.boi_token = "<image>"
        processor._processor.video_token = "<frame>"
        processor._processor.eoi_token = "</image>"

        def render(_, videos, **kwargs):
            outputs = processor._processor.video_processor(
                videos,
                video_metadata=kwargs.get("videos_kwargs", {}).get("video_metadata"),
                do_sample_frames=kwargs["do_sample_frames"],
                do_resize=False,
                return_metadata=True,
            )
            return [
                processor._processor.replace_video_token(outputs, i).split()[::2]
                for i in range(len(videos))
            ]

        raw_frames = torch.zeros(4, 3, 48, 48, dtype=torch.uint8)
        with patch.object(
            BaseMultimodalProcessor, "process_mm_data", side_effect=render
        ):
            timestamps = processor.process_mm_data(
                "<video><video>", videos=[video, raw_frames]
            )

        self.assertEqual(
            timestamps,
            [
                ["00:00", "00:02", "00:05", "00:07"],
                ["00:00", "00:00", "00:00", "00:00"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
