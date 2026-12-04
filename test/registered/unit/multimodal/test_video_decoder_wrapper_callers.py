"""Processors must read loaded videos through VideoDecoderWrapper's API.

``load_video`` returns a ``VideoDecoderWrapper``. Ernie4.5-VL and NVILA still
called the decord reader API on it (``get_avg_fps``, ``get_batch``,
``asnumpy``), which the wrapper does not have, so every video request to those
models raised ``AttributeError``.
"""

import asyncio
import unittest
from types import SimpleNamespace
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

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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


class TestQwenVLCpuFallback(CustomTestCase):
    """preprocess_video_sync retries decode and resize on CPU after GPU OOM."""

    def _make_cuda_vr(self):
        """A VideoDecoderWrapper-like object configured for CUDA that fails once."""
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        vr._source = b"fake-video-bytes"
        vr._tc_kwargs = {"dimension_order": "NHWC", "device": "cuda"}
        return vr

    def _run(self, vr, flag):
        from sglang.srt.multimodal.qwen_vl_media_processing import (
            preprocess_video_sync,
        )

        return preprocess_video_sync(vr, retry_on_cpu_after_gpu_oom=flag)

    def test_decode_error_retries_on_cpu(self):
        from sglang.srt.multimodal.qwen_vl_media_processing import _decode_frames

        vr = self._make_cuda_vr()
        calls = []

        def mock_decode(indices):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("Failed to create NVDEC decoder: 2")
            return torch.from_numpy(_frames(16, 28, 56))

        vr.get_frames_as_tensor = mock_decode

        def mock_wrapper(source, device="cpu", **kw):
            w = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
            w._source = source
            return w

        with (
            patch(
                "sglang.srt.multimodal.qwen_vl_media_processing.VideoDecoderWrapper",
                mock_wrapper,
            ),
            patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"),
        ):
            # Driven directly: patching the module's VideoDecoderWrapper with a
            # factory would break preprocess_video_sync's isinstance check.
            video = _decode_frames(vr, [0, 1, 2], True)

        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(video.numpy(), _frames(16, 28, 56)[[0, 1, 2]])

    def test_decode_error_flag_off(self):
        vr = self._make_cuda_vr()
        vr.get_frames_as_tensor = lambda idx: (_ for _ in ()).throw(
            RuntimeError("Failed to create NVDEC decoder: 2")
        )
        with self.assertRaises(RuntimeError):
            self._run(vr, False)

    def test_decode_error_non_cuda_decoder(self):
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        vr._tc_kwargs = {"dimension_order": "NHWC"}
        vr.get_frames_as_tensor = lambda idx: (_ for _ in ()).throw(
            RuntimeError("corrupted video")
        )
        with self.assertRaises(RuntimeError):
            self._run(vr, True)

    def test_decode_error_no_tc_kwargs(self):
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        vr.get_frames_as_tensor = lambda idx: (_ for _ in ()).throw(
            RuntimeError("corrupted video")
        )
        with self.assertRaises(RuntimeError):
            self._run(vr, True)

    def test_multi_video_partial_decode_fallback(self):
        """One video's CUDA decoder fails once among videos that never fail.

        The fallback must be invisible to the request: the video that fell
        back produces the same frames and metadata as the videos that never
        took the CPU path.
        """
        from sglang.srt.multimodal.qwen_vl_media_processing import (
            preprocess_qwen3_vl_video_sync,
        )

        frames = _frames(16, 28, 56)

        def make_vr(fails_once):
            vr = _InMemoryVideo(frames, fps=8.0)
            vr._source = b"fake-video-bytes"
            vr._tc_kwargs = {"dimension_order": "NHWC", "device": "cuda"}
            if fails_once:
                attempts = []

                def get_frames(indices):
                    if not attempts:
                        attempts.append(1)
                        raise RuntimeError("Failed to create NVDEC decoder: 2")
                    return torch.from_numpy(frames[indices])

                vr.get_frames_as_tensor = get_frames
            return vr

        def mock_wrapper(source, device="cpu", **kw):
            w = _InMemoryVideo(frames, fps=8.0)
            w._source = source
            return w

        videos = [make_vr(True), make_vr(False), make_vr(False)]
        with (
            patch(
                "sglang.srt.multimodal.qwen_vl_media_processing.VideoDecoderWrapper",
                mock_wrapper,
            ),
            patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"),
        ):
            processed = [
                preprocess_qwen3_vl_video_sync(
                    vr,
                    image_factor=28,
                    video_config={},
                    retry_on_cpu_after_gpu_oom=True,
                )
                for vr in videos
            ]

        first_frames, first_metadata = processed[0]
        for frames_i, metadata_i in processed[1:]:
            self.assertTrue(torch.equal(first_frames, frames_i))
            self.assertEqual(first_metadata, metadata_i)

    def test_multi_video_partial_resize_fallback(self):
        """One video's GPU resize OOMs once among videos that never OOM."""
        import torchvision.transforms.functional as TF

        from sglang.srt.multimodal.qwen_vl_media_processing import (
            preprocess_qwen3_vl_video_sync,
        )

        orig_resize = TF.resize
        attempts = []

        def mock_resize(video, size, **kw):
            attempts.append(video)
            if len(attempts) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return orig_resize(video, size, **kw)

        videos = [_InMemoryVideo(_frames(16, 28, 56), fps=8.0) for _ in range(3)]
        with patch("torchvision.transforms.functional.resize", side_effect=mock_resize):
            processed = [
                preprocess_qwen3_vl_video_sync(
                    vr,
                    image_factor=28,
                    video_config={},
                    retry_on_cpu_after_gpu_oom=True,
                )
                for vr in videos
            ]

        # The first video resized twice (OOM, then the CPU retry); the others
        # once. Identical content must give identical frames either way.
        self.assertEqual(len(attempts), 4)
        first_frames = processed[0][0]
        for frames_i, _ in processed[1:]:
            self.assertTrue(torch.equal(first_frames, frames_i))

    def test_resize_oom_retries_on_cpu(self):
        import torchvision.transforms.functional as TF

        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        calls = []
        orig_resize = TF.resize

        def mock_resize(video, size, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return orig_resize(video, size, **kw)

        with (
            patch(
                "torchvision.transforms.functional.resize",
                side_effect=mock_resize,
            ),
            patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"),
        ):
            video, meta = self._run(vr, True)

        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(video)

    def test_resize_oom_flag_off(self):
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)

        def mock_resize(video, size, **kw):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        with (
            patch(
                "torchvision.transforms.functional.resize",
                side_effect=mock_resize,
            ),
            self.assertRaises(torch.cuda.OutOfMemoryError),
        ):
            self._run(vr, False)

    def test_token_space_strategy_enables_retry(self):
        """The strategy passes a live flag down, not a getattr that defaults off."""
        from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
            QwenTokenSpaceProcessStrategy,
        )

        hf_config = SimpleNamespace(
            model_type="qwen3_vl",
            image_token_id=151655,
            video_token_id=151656,
            vision_start_token_id=151652,
            vision_end_token_id=151653,
            vision_config=SimpleNamespace(temporal_patch_size=2, spatial_merge_size=2),
        )
        strategy = QwenTokenSpaceProcessStrategy(hf_config, SimpleNamespace())
        self.assertTrue(strategy.retry_on_cpu_after_gpu_oom)


class TestMixedDeviceProcessor(CustomTestCase):
    """Mixed [cuda, cpu] video tensors through the HF Qwen2VL processor.

    The CPU fallback hands the processor a CPU tensor; a batch can then mix
    GPU- and CPU-resident videos, which the processor must handle bit-exactly.
    """

    def test_mixed_videos_bit_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available on this machine")

        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        proc = Qwen2VLImageProcessor(
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        vid_gpu = torch.randint(
            0, 255, (8, 1020, 1920, 3), dtype=torch.uint8, device="cuda"
        )
        vid_cpu = vid_gpu.cpu().pin_memory()

        out_mixed = proc(
            images=[vid_gpu, vid_cpu],
            device="cuda",
            do_resize=True,
            do_rescale=True,
            do_normalize=True,
            return_tensors="pt",
        )
        out_ref = proc(
            images=[vid_gpu, vid_gpu.clone()],
            device="cuda",
            do_resize=True,
            do_rescale=True,
            do_normalize=True,
            return_tensors="pt",
        )
        self.assertTrue(torch.equal(out_mixed["pixel_values"], out_ref["pixel_values"]))

    def test_mixed_videos_cpu_first(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available on this machine")

        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        proc = Qwen2VLImageProcessor(
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        vid_gpu = torch.randint(
            0, 255, (8, 480, 640, 3), dtype=torch.uint8, device="cuda"
        )
        vid_cpu = vid_gpu.cpu().pin_memory()

        out = proc(
            images=[vid_cpu, vid_gpu],
            device="cuda",
            do_resize=True,
            do_rescale=True,
            do_normalize=True,
            return_tensors="pt",
        )
        self.assertEqual(out["pixel_values"].device.type, "cuda")

    def test_multi_video_partial_fallback_mixed_devices(self):
        """A batch where one video fell back to CPU and the rest stayed on GPU.

        The per-item HF video processor call normalizes the device before
        compute, so the mixed batch merges into one uniform, bit-exact result;
        merging the raw mixed-device items instead would fail on torch.cat.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available on this machine")

        from transformers.models.qwen2_vl.video_processing_qwen2_vl import (
            Qwen2VLVideoProcessor,
        )

        from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
            concat_media_features,
        )

        frames = _frames(4, 28, 56)
        fell_back = torch.from_numpy(frames).permute(0, 3, 1, 2)
        stayed_gpu = fell_back.cuda()
        self.assertEqual(fell_back.device.type, "cpu")
        self.assertEqual(stayed_gpu.device.type, "cuda")
        # The raw mixed state cannot merge; the per-item processor call must
        # absorb the device placement.
        with self.assertRaises(RuntimeError):
            torch.cat([stayed_gpu, fell_back])

        proc = Qwen2VLVideoProcessor(
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        out_fell_back = proc(
            [fell_back], do_sample_frames=False, device="cuda", return_tensors="pt"
        )
        out_stayed = proc(
            [stayed_gpu], do_sample_frames=False, device="cuda", return_tensors="pt"
        )
        self.assertEqual(out_fell_back["pixel_values_videos"].device.type, "cuda")
        self.assertTrue(
            torch.equal(
                out_fell_back["pixel_values_videos"],
                out_stayed["pixel_values_videos"],
            )
        )
        merged = concat_media_features(
            [
                {"pixel_values_videos": out_fell_back["pixel_values_videos"]},
                {"pixel_values_videos": out_stayed["pixel_values_videos"]},
            ]
        )
        self.assertEqual(merged["pixel_values_videos"].device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
