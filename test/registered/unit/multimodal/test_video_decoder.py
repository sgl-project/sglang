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
    TorchCodecBackend,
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
    def __init__(self, frames: np.ndarray | torch.Tensor):
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    def get_batch(self, indices):
        batch = self._frames[indices]
        return batch if isinstance(batch, torch.Tensor) else _FakeDecordBatch(batch)


class _FramesBackend(VideoDecoderBackend):
    """A third-party backend with fixed-width metadata and strided frames."""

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

    def test_get_frames_as_tensor_torchcodec_no_pin(self):
        frames = torch.from_numpy(_make_frames(8, 32, 48))
        indices = [0, 2, 4, 2, 1, 5]

        def _fake_ctor(source, **kwargs):
            return _FakeTorchCodecDecoder(frames)

        decoders = SimpleNamespace(VideoDecoder=_fake_ctor)
        for name, threads in (("auto", 1), ("torchcodec", 2)):
            with (
                self.subTest(backend=name, threads=threads),
                envs.SGLANG_VIDEO_DECODER_BACKEND.override(name),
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
        for batch in (frames, torch.from_numpy(frames)):
            decord = SimpleNamespace(
                VideoReader=lambda path, ctx: _FakeDecordReader(batch),
                cpu=lambda i: None,
            )
            with (
                self.subTest(bridge=type(batch)),
                envs.SGLANG_VIDEO_DECODER_BACKEND.override("decord"),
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

    def test_load_video_requests_the_platform_device_unless_disabled(self):
        """A plugin can serve an accelerator request on CPU."""
        factory = Mock(return_value=_FramesBackend(_make_frames()))
        register_video_decoder_backend("in_memory", factory)
        with (
            envs.SGLANG_VIDEO_DECODER_BACKEND.override("in_memory"),
            patch("sglang.srt.platforms.current_platform.device_type", "xpu"),
        ):
            for use_gpu, requested in ((True, "xpu"), (False, "cpu")):
                with load_video(b"video", use_gpu=use_gpu) as video:
                    self.assertEqual(factory.call_args.kwargs["device"], requested)
                    self.assertEqual(video.device, "cpu")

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

    def test_singleton_negative_stride_is_safe_for_torch(self):
        """A reversed singleton passes NumPy's contiguity check but fails in torch."""
        frames = _make_frames(1, 16, 16)
        view = frames[::-1]
        self.assertTrue(view.flags.c_contiguous)
        backend = _FramesBackend(frames)
        backend.get_frames_at = lambda indices: view
        register_video_decoder_backend("singleton", lambda source, **kwargs: backend)
        with (
            envs.SGLANG_VIDEO_DECODER_BACKEND.override("singleton"),
            VideoDecoderWrapper(b"video") as video,
        ):
            expected = torch.from_numpy(frames)
            self.assertTrue(torch.equal(torch.from_numpy(video[:]), expected))
            self.assertTrue(
                torch.equal(torch.from_numpy(video.get_frames_at([0])), expected)
            )
            self.assertTrue(torch.equal(video.get_frames_as_tensor([0]), expected))

    def test_missing_dimensions_use_the_device_backend_read(self):
        """A raw frame probe bypasses a device plugin's indexing guard."""

        class DeviceBackend(TorchCodecBackend):
            def _open(self):
                return SimpleNamespace(
                    metadata=SimpleNamespace(height=None, width=None)
                )

            def __getitem__(self, idx):
                return frames[idx]

        frames = _make_frames(1, 16, 32)
        backend = DeviceBackend(b"video", device="cpu", num_decode_threads=1)
        self.assertEqual(backend.frame_shape, (16, 32))

    def test_close_releases_the_source_even_if_backend_cleanup_fails(self):
        """A failing plugin must not keep the video alive or run cleanup twice."""
        backend = _FramesBackend(_make_frames())
        register_video_decoder_backend("broken", lambda source, **kwargs: backend)
        with envs.SGLANG_VIDEO_DECODER_BACKEND.override("broken"):
            video = VideoDecoderWrapper(b"video")
        with patch.object(backend, "close", side_effect=RuntimeError) as close:
            with self.assertRaises(RuntimeError):
                video.close()
            video.close()
            close.assert_called_once()
        self.assertIsNone(video.source_bytes)

    def test_only_auto_falls_back_when_torchcodec_is_unavailable(self):
        with patch.dict("sys.modules", {"torchcodec.decoders": None}):
            self.assertIs(
                video_decoder.get_video_decoder_backend("auto"),
                video_decoder.DecordBackend,
            )
            with (
                envs.SGLANG_VIDEO_DECODER_BACKEND.override("torchcodec"),
                self.assertRaises(ImportError),
            ):
                load_video(b"video", use_gpu=False)

    def test_backend_oom_is_not_a_client_error(self):
        """An allocation failure during open used to flag a valid video as corrupt."""
        oom = torch.OutOfMemoryError("decoder allocation failed")
        register_video_decoder_backend("oom", Mock(side_effect=oom))
        with (
            envs.SGLANG_VIDEO_DECODER_BACKEND.override("oom"),
            self.assertRaises(torch.OutOfMemoryError) as caught,
        ):
            load_video(b"video")
        self.assertIs(caught.exception, oom)

    def test_an_unregistered_backend_is_not_a_client_error(self):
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
