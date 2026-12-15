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
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.multimodal import media_budget
from sglang.srt.multimodal.media_io import load_video
from sglang.srt.multimodal.processors import cosmos3_edge, ernie45_vl
from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor
from sglang.srt.multimodal.qwen_vl_media_processing import (
    preprocess_qwen3_vl_video_sync,
    preprocess_video_sync,
    smart_nframes,
    smart_resize,
)
from sglang.srt.utils import video_decoder
from sglang.srt.utils.video_decoder import (
    VideoDecoderBackend,
    VideoDecoderWrapper,
    register_video_decoder_backend,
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
    def __init__(self, frames: np.ndarray):
        self._frames = frames

    def __getitem__(self, idx):
        return self._frames[idx]

    def get_batch(self, indices):
        return _FakeDecordBatch(self._frames[indices].copy())


class _FramesBackend(VideoDecoderBackend):
    """A third-party backend: only the abstract members, over in-memory frames."""

    def __init__(self, frames: np.ndarray):
        self._bgr = frames[..., ::-1].copy()
        self.reads = []

    def __len__(self):
        return len(self._bgr)

    @property
    def avg_fps(self) -> float:
        return 8.0

    @property
    def frame_shape(self):
        # Fixed-width sizes, as a C decoder reports them: 16 * 16 wraps to 0 in uint8.
        return np.uint8(self._bgr.shape[1:3])

    def get_frames_at(self, indices):
        self.reads.append(list(indices))
        # RGB as a view with negative strides, which torch.from_numpy rejects.
        return self._bgr[indices][..., ::-1]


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
    def _forbid_pin_memory(self):
        return patch.object(
            torch.Tensor,
            "pin_memory",
            side_effect=AssertionError(
                "CPU video decode/preprocess must not call pin_memory()"
            ),
        )

    def test_get_frames_as_tensor_torchcodec_single_thread_no_pin(self):
        frames = torch.from_numpy(_make_frames(6, 32, 48))

        def _fake_ctor(source, **kwargs):
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            self._forbid_pin_memory(),
        ):
            wrapper = VideoDecoderWrapper(b"fake", num_decode_threads=1)
            out = wrapper.get_frames_as_tensor([0, 2, 4])

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertTrue(torch.equal(out, frames[[0, 2, 4]]))

    def test_get_frames_as_tensor_torchcodec_parallel_no_pin(self):
        frames = torch.from_numpy(_make_frames(8, 32, 48))

        def _fake_ctor(source, **kwargs):
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            self._forbid_pin_memory(),
        ):
            wrapper = VideoDecoderWrapper(b"fake", num_decode_threads=2)
            out = wrapper.get_frames_as_tensor([0, 1, 2, 3, 4, 5])

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertTrue(torch.equal(out, frames[[0, 1, 2, 3, 4, 5]]))

    def test_get_frames_as_tensor_decord_no_pin(self):
        frames = _make_frames(6, 32, 48)
        decord = SimpleNamespace(
            VideoReader=lambda path, ctx: _FakeDecordReader(frames), cpu=lambda i: None
        )

        with (
            patch.object(video_decoder, "_BACKEND", "decord"),
            patch.dict("sys.modules", {"decord": decord}),
            self._forbid_pin_memory(),
        ):
            wrapper = VideoDecoderWrapper("clip.mp4")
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

    def test_env_var_selects_a_registered_backend_under_the_wrapper_budget(self):
        """A backend registered after import serves the video.
        Reads are bounded and contiguous, despite uint8 sizes and negative strides."""
        frames = _make_frames(4, 16, 16)
        backend = _FramesBackend(frames)
        opened = []

        def factory(source, **kwargs):
            opened.append((source, kwargs))
            return backend

        register_video_decoder_backend("in_memory", factory)
        with envs.SGLANG_VIDEO_DECODER_BACKEND.override("in_memory"):
            video = VideoDecoderWrapper(b"video", device="cuda", num_decode_threads=2)

        self.assertEqual(
            opened, [(b"video", {"device": "cuda", "num_decode_threads": 2})]
        )
        expected = torch.from_numpy(frames)
        self.assertTrue(torch.equal(torch.from_numpy(video[-1]), expected[3]))
        out = torch.from_numpy(video.get_frames_at([1]))
        self.assertTrue(torch.equal(out, expected[[1]]))
        out = video.get_frames_as_tensor([0, 2])
        self.assertTrue(torch.equal(out, expected[[0, 2]]))
        with patch.object(media_budget, "MAX_DECODED_BYTES", 16 * 16 * 3):
            for read in (
                lambda: video.get_frames_at([0, 1]),
                lambda: video.get_frames_as_tensor([0, 1]),
                lambda: video[0:2],
            ):
                self.assertRaises(media_budget.MediaBudgetExceeded, read)
        self.assertEqual(backend.reads, [[3], [1], [0, 2]])

    def test_an_unregistered_backend_is_not_a_client_error(self):
        """load_video reports every error but ImportError as a bad payload."""
        with (
            envs.SGLANG_VIDEO_DECODER_BACKEND.override("not_installed"),
            self.assertRaises(ImportError),
        ):
            load_video(b"video")

    def test_registration_cannot_replace_a_backend(self):
        """A built-in name cannot be re-pointed, and "auto" cannot be registered."""
        for name in ("auto", "torchcodec", "decord"):
            with self.assertRaises(ValueError):
                register_video_decoder_backend(name, _FramesBackend)


if __name__ == "__main__":
    unittest.main()
