"""CPU video decoding and preprocessing must not pin host memory.

Pinning decoded CPU video frames allocates large variable-sized buffers through
PyTorch's CachingHostAllocator (which never returns freed blocks to the OS) and
implicitly initializes a CUDA primary context on GPU 0 from the tokenizer
process even when video decoding/preprocessing runs on CPU.
"""

import asyncio
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.multimodal import media_budget
from sglang.srt.multimodal.media_io import load_video
from sglang.srt.multimodal.processors import cosmos3_edge, ernie45_vl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor
from sglang.srt.multimodal.qwen_vl_media_processing import (
    preprocess_qwen3_vl_video_sync,
    preprocess_video_sync,
    smart_nframes,
    smart_resize,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import video_decoder
from sglang.srt.utils.video_decoder import (
    VideoDecoderBackend,
    VideoDecoderWrapper,
    register_video_decoder_backend,
    select_video_decoder_backend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _InMemoryVideo(VideoDecoderWrapper):
    def __init__(self, frames: np.ndarray, fps: float = 8.0):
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


def _make_frames(num_frames: int = 8, height: int = 56, width: int = 84) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (num_frames, height, width, 3), dtype=np.uint8)


class _FakeTorchCodecDecoder:
    def __init__(self, frames: torch.Tensor):
        self._frames = frames
        self.metadata = SimpleNamespace(
            height=int(frames.shape[1]), width=int(frames.shape[2])
        )

    def get_frames_at(self, indices):
        return SimpleNamespace(data=self._frames[indices].clone())


class _FakeDecordBatch:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def asnumpy(self):
        return self._arr


class _FakeDecordReader:
    def __init__(self, frames: np.ndarray | torch.Tensor):
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    def get_batch(self, indices):
        batch = self._frames[indices]
        return batch if isinstance(batch, torch.Tensor) else _FakeDecordBatch(batch)


class _FramesBackend(VideoDecoderBackend):
    def __init__(self, frames: np.ndarray):
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    @property
    def avg_fps(self) -> float:
        return 8.0

    def get_frames_at(self, indices):
        return self._frames[indices]


class TestMediaGeometry(CustomTestCase):
    def test_frame_limits(self):
        for total, qwen, ernie in [(9, 4, 8), (120, 8, 16), (12000, 768, 180)]:
            self.assertEqual(smart_nframes({}, total, 30), qwen)
            self.assertEqual(ernie45_vl.smart_nframes({}, total, 30), ernie)
        for sample in (smart_nframes, ernie45_vl.smart_nframes):
            self.assertEqual(sample({"max_frames": 7}, 120, 30), 6)
            self.assertEqual(sample({"nframes": 12}, 120, 30), 12)

    def test_aspect_ratio_policy(self):
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            smart_resize(1, 201)
        self.assertEqual(ernie45_vl.smart_resize(1, 201), (28, 5600))
        self.assertEqual(MiMoProcessor.smart_resize(1, 201, 28, 1, 200000), (28, 5628))

    def test_cosmos_budget_spans_frames(self):
        resize = cosmos3_edge._smart_resize
        budget = dict(factor=16, min_pixels=256, max_pixels=4096)
        self.assertEqual(resize(64, 64, num_frames=4, **budget), (32, 32))
        self.assertEqual(resize(16, 256, num_frames=4, **budget), (16, 128))


class TestVideoDecoderNoPinMemory(CustomTestCase):
    def setUp(self):
        self.addCleanup(select_video_decoder_backend, "auto")

    def _forbid_pin_memory(self):
        return patch.object(
            torch.Tensor,
            "pin_memory",
            side_effect=AssertionError(
                "CPU video decode/preprocess must not call pin_memory()"
            ),
        )

    def test_get_frames_as_tensor_torchcodec_no_pin(self):
        frames = torch.from_numpy(_make_frames(8, 32, 48))
        indices = [0, 2, 4, 2, 1, 5]

        def _fake_ctor(source, **kwargs):
            return _FakeTorchCodecDecoder(frames)

        decoders = SimpleNamespace(VideoDecoder=_fake_ctor)
        for name, threads in (("auto", 1), ("torchcodec", 2)):
            select_video_decoder_backend(name)
            with (
                self.subTest(backend=name, threads=threads),
                patch.dict("sys.modules", {"torchcodec.decoders": decoders}),
                self._forbid_pin_memory(),
                VideoDecoderWrapper(b"fake", num_decode_threads=threads) as wrapper,
            ):
                out = wrapper.get_frames_as_tensor(indices)
                self.assertEqual(out.device.type, "cpu")
                self.assertFalse(out.is_pinned())
                self.assertTrue(torch.equal(out, frames[indices]))

    def test_get_frames_as_tensor_decord_no_pin(self):
        """Decord's torch bridge returns tensors with no asnumpy method."""
        frames = _make_frames(6, 32, 48)
        select_video_decoder_backend("decord")
        for batch in (frames, torch.from_numpy(frames)):
            decord = SimpleNamespace(
                VideoReader=lambda path, ctx: _FakeDecordReader(batch),
                cpu=lambda i: None,
            )
            with (
                self.subTest(bridge=type(batch)),
                patch.dict("sys.modules", {"decord": decord}),
                self._forbid_pin_memory(),
                VideoDecoderWrapper("clip.mp4") as wrapper,
            ):
                np.testing.assert_array_equal(wrapper[-1], frames[-1])
                np.testing.assert_array_equal(wrapper[::2], frames[::2])
                np.testing.assert_array_equal(
                    wrapper.get_frames_at([3, 1, 3]), frames[[3, 1, 3]]
                )
                out = wrapper.get_frames_as_tensor([1, 3, 5])
                self.assertEqual(out.device.type, "cpu")
                self.assertFalse(out.is_pinned())
                np.testing.assert_array_equal(out.numpy(), frames[[1, 3, 5]])

    def test_preprocess_video_sync_no_pin(self):
        video = _InMemoryVideo(_make_frames(8, 56, 84), fps=4.0)
        with self._forbid_pin_memory():
            out, metadata = preprocess_video_sync(video, video_config={"nframes": 4})

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertEqual(out.shape[0], 4)
        self.assertEqual(metadata["total_num_frames"], 8)

    def test_preprocess_qwen3_vl_video_sync_no_pin(self):
        video = _InMemoryVideo(_make_frames(8, 64, 96), fps=4.0)
        with self._forbid_pin_memory():
            out, metadata = preprocess_qwen3_vl_video_sync(
                video, image_factor=32, video_config={"nframes": 4}
            )

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertEqual(out.shape[0], 4)
        self.assertEqual(metadata["total_num_frames"], 8)

    def test_ernie45_vl_preprocess_video_no_pin(self):
        video = _InMemoryVideo(_make_frames(8, 56, 84), fps=4.0)
        with self._forbid_pin_memory():
            out, metadata = asyncio.run(ernie45_vl.preprocess_video(video))

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertEqual(out.shape[0], 8)
        self.assertEqual(metadata["total_num_frames"], 8)

    def test_real_cpu_video_decode_no_pin(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = str(Path(tmpdir) / "clip.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=1:size=128x96:rate=8",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    mp4_path,
                ],
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._forbid_pin_memory():
                for num_threads in (1, 2):
                    with VideoDecoderWrapper(
                        mp4_path, device="cpu", num_decode_threads=num_threads
                    ) as decoder:
                        out = decoder.get_frames_as_tensor([0, 2, 4, 6])
                        self.assertEqual(out.shape, (4, 96, 128, 3))
                        self.assertEqual(out.device.type, "cpu")
                        self.assertFalse(out.is_pinned())


class TestVideoDecoderBackendSelection(CustomTestCase):
    def setUp(self):
        self.enterContext(patch.dict(video_decoder._VIDEO_DECODER_BACKENDS))
        self.addCleanup(select_video_decoder_backend, "auto")

    def test_unknown_backend_fails_at_selection(self):
        """A misspelled backend used to fail only on the first video request."""
        with self.assertRaisesRegex(ValueError, "missing_backend"):
            select_video_decoder_backend("missing_backend")

    def test_registered_backend_decodes_within_the_wrapper_budget(self):
        frames = _make_frames()
        factory = Mock(return_value=_FramesBackend(frames))
        register_video_decoder_backend("in_memory", factory)
        # Selected as in serving: by the processor built from the server arguments.
        server_args = self.enterContext(
            get_context().override_server_args(
                video_decoder_backend="in_memory",
                mm_process_config={},
                skip_tokenizer_init=True,
            )
        )
        with patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()):
            processor = BaseMultimodalProcessor(
                None, server_args, None, "cpu", skip_mm_pool=True
            )
        self.addCleanup(processor.shutdown)
        with (
            patch("sglang.srt.platforms.current_platform.device_type", "xpu"),
            patch.object(media_budget, "MAX_DECODED_BYTES", frames[0].nbytes),
            load_video(b"video") as video,
        ):
            factory.assert_called_once_with(
                b"video", device="xpu", num_decode_threads=0
            )
            self.assertEqual(video.device, "cpu")
            torch.testing.assert_close(
                video.get_frames_as_tensor([0]), torch.from_numpy(frames[:1])
            )
            with self.assertRaises(media_budget.MediaBudgetExceeded):
                video.get_frames_as_tensor([0, 1])

    def test_only_auto_falls_back_when_torchcodec_is_unavailable(self):
        with patch.dict("sys.modules", {"torchcodec.decoders": None}):
            self.assertIs(
                video_decoder.get_video_decoder_backend("auto"),
                video_decoder.DecordBackend,
            )
            select_video_decoder_backend("torchcodec")
            with self.assertRaises(ImportError):
                load_video(b"video", use_gpu=False)

    def test_backend_oom_is_not_a_client_error(self):
        """An allocation failure during open used to flag a valid video as corrupt."""
        oom = torch.OutOfMemoryError("decoder allocation failed")
        register_video_decoder_backend("oom", Mock(side_effect=oom))
        select_video_decoder_backend("oom")
        with self.assertRaises(torch.OutOfMemoryError) as caught:
            load_video(b"video")
        self.assertIs(caught.exception, oom)


if __name__ == "__main__":
    unittest.main()
