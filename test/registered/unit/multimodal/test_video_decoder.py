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
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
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
        wrapper = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
        wrapper._decoder = _FakeTorchCodecDecoder(frames)
        wrapper._num_decode_threads = 1
        wrapper._source = None
        wrapper._tc_kwargs = {"dimension_order": "NHWC"}

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            self._forbid_pin_memory(),
        ):
            out = wrapper.get_frames_as_tensor([0, 2, 4])

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertTrue(torch.equal(out, frames[[0, 2, 4]]))

    def test_get_frames_as_tensor_torchcodec_parallel_no_pin(self):
        frames = torch.from_numpy(_make_frames(8, 32, 48))
        wrapper = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
        wrapper._decoder = _FakeTorchCodecDecoder(frames)
        wrapper._num_decode_threads = 2
        wrapper._source = b"fake"
        wrapper._tc_kwargs = {"dimension_order": "NHWC"}

        def _fake_ctor(source, **kwargs):
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            self._forbid_pin_memory(),
        ):
            out = wrapper.get_frames_as_tensor([0, 1, 2, 3, 4, 5])

        self.assertEqual(out.device.type, "cpu")
        self.assertFalse(out.is_pinned())
        self.assertTrue(torch.equal(out, frames[[0, 1, 2, 3, 4, 5]]))

    def test_get_frames_as_tensor_decord_no_pin(self):
        frames = _make_frames(6, 32, 48)
        wrapper = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
        wrapper._decoder = _FakeDecordReader(frames)
        wrapper._num_decode_threads = 1

        with (
            patch.object(video_decoder, "_BACKEND", "decord"),
            self._forbid_pin_memory(),
        ):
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

    def test_cpu_auto_threading_budget_scaling(self):
        cases = [
            # (available_cpus, num_frames, dec_arg, ff_arg, expected_dec, expected_ff)
            (1, 60, 0, 0, 1, 1),
            (2, 60, 0, 0, 2, 1),
            (4, 60, 0, 0, 2, 2),
            (8, 60, 0, 0, 2, 4),
            (16, 60, 0, 0, 4, 4),
            (32, 60, 0, 0, 8, 4),
            (192, 60, 0, 0, 8, 4),
            # Small frame count caps decoder instances.
            (192, 3, 0, 0, 3, 4),
            # Legacy ff=1 recovers up to 16 single-threaded decoders.
            (192, 60, 0, 1, 16, 1),
            (8, 60, 0, 1, 8, 1),
            # Explicit decoder count with auto ff fills remaining budget up to 4.
            (32, 60, 4, 0, 4, 4),
            (32, 60, 16, 0, 16, 2),
            # Both explicit pass through (decoders clamped to num_frames).
            (192, 60, 6, 3, 6, 3),
            (192, 4, 6, 3, 4, 3),
        ]
        for cpus, num_frames, dec_arg, ff_arg, exp_dec, exp_ff in cases:
            with (
                self.subTest(cpus=cpus, n=num_frames, dec=dec_arg, ff=ff_arg),
                patch.object(video_decoder, "available_cpu_count", return_value=cpus),
            ):
                dec, ff = video_decoder._resolve_cpu_parallel_threading(
                    num_frames, dec_arg, ff_arg
                )
                self.assertEqual((dec, ff), (exp_dec, exp_ff))
                if dec_arg <= 0 and ff_arg <= 0:
                    self.assertLessEqual(dec * ff, min(cpus, 32))

    def test_env_var_overrides_video_decode_and_ffmpeg_threads(self):
        frames = torch.from_numpy(_make_frames(16, 32, 48))
        recorded_kwargs = []

        def _fake_ctor(source, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            patch.object(video_decoder, "available_cpu_count", return_value=64),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_VIDEO_DECODE_THREADS": "4",
                    "SGLANG_VIDEO_FFMPEG_THREADS": "1",
                },
            ),
        ):
            # Env vars apply when constructor arguments are 0 (auto).
            wrapper = VideoDecoderWrapper(b"fake", device="cpu")
            self.assertEqual(wrapper._num_decode_threads, 4)
            self.assertEqual(wrapper._num_ffmpeg_threads, 1)
            self.assertEqual(recorded_kwargs[-1], {"dimension_order": "NHWC"})

            recorded_kwargs.clear()
            out = wrapper.get_frames_as_tensor(list(range(8)))
            self.assertTrue(torch.equal(out, frames[:8]))
            self.assertEqual(len(recorded_kwargs), 4)
            self.assertTrue(
                all("num_ffmpeg_threads" not in kw for kw in recorded_kwargs)
            )

            # Explicit constructor arguments take precedence over env vars.
            recorded_kwargs.clear()
            explicit = VideoDecoderWrapper(
                b"fake", device="cpu", num_decode_threads=2, num_ffmpeg_threads=3
            )
            self.assertEqual(explicit._num_decode_threads, 2)
            self.assertEqual(explicit._num_ffmpeg_threads, 3)
            self.assertEqual(
                recorded_kwargs[-1],
                {"dimension_order": "NHWC", "num_ffmpeg_threads": 3},
            )

    def test_load_video_cpu_uses_auto_ffmpeg_threads(self):
        frames = torch.from_numpy(_make_frames(16, 32, 48))
        recorded_kwargs = []

        def _fake_ctor(source, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            patch.object(video_decoder, "available_cpu_count", return_value=64),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_VIDEO_DECODE_THREADS": "0",
                    "SGLANG_VIDEO_FFMPEG_THREADS": "0",
                },
            ),
        ):
            wrapper = load_video(b"fake-video-bytes", use_gpu=False)
            self.assertEqual(
                recorded_kwargs[-1],
                {"dimension_order": "NHWC", "num_ffmpeg_threads": 4},
            )
            recorded_kwargs.clear()
            out = wrapper.get_frames_as_tensor(list(range(16)))
            self.assertTrue(torch.equal(out, frames))
            # Auto on 64 CPUs selects 8 decoders x 4 FFmpeg threads.
            self.assertEqual(len(recorded_kwargs), 8)
            self.assertTrue(
                all(kw.get("num_ffmpeg_threads") == 4 for kw in recorded_kwargs)
            )

            # on_cpu() preserves configured thread counts cleanly.
            recorded_kwargs.clear()
            cpu_copy = wrapper.on_cpu()
            self.assertEqual(cpu_copy._num_decode_threads, wrapper._num_decode_threads)
            self.assertEqual(cpu_copy._num_ffmpeg_threads, wrapper._num_ffmpeg_threads)

    def test_lazy_prealloc_skips_torch_cat_including_rotated_metadata(self):
        frames = torch.from_numpy(_make_frames(8, 32, 48))

        class _RotatedMetadataDecoder(_FakeTorchCodecDecoder):
            def __init__(self, data: torch.Tensor):
                super().__init__(data)
                # Metadata reports swapped dimensions (e.g., 90-deg rotation tag).
                self.metadata = SimpleNamespace(
                    height=int(data.shape[2]), width=int(data.shape[1])
                )

        for decoder_cls in (_FakeTorchCodecDecoder, _RotatedMetadataDecoder):
            with (
                self.subTest(decoder=decoder_cls.__name__),
                patch.object(video_decoder, "_BACKEND", "torchcodec"),
                patch.object(
                    video_decoder,
                    "VideoDecoder",
                    lambda src, **kw: decoder_cls(frames),
                    create=True,
                ),
                patch.object(
                    torch,
                    "cat",
                    side_effect=AssertionError(
                        "CPU lazy pre-allocation must not call torch.cat()"
                    ),
                ),
                self._forbid_pin_memory(),
            ):
                wrapper = VideoDecoderWrapper(
                    b"fake", device="cpu", num_decode_threads=3, num_ffmpeg_threads=2
                )
                out = wrapper.get_frames_as_tensor([0, 1, 2, 3, 4, 5, 6])
                self.assertTrue(out.is_contiguous())
                self.assertEqual(out.dtype, torch.uint8)
                self.assertTrue(torch.equal(out, frames[[0, 1, 2, 3, 4, 5, 6]]))

    def test_lazy_prealloc_noncontiguous_chunk_falls_back_to_torch_cat(self):
        frames = torch.from_numpy(_make_frames(6, 32, 48))

        class _NonContiguousChunkDecoder(_FakeTorchCodecDecoder):
            def get_frames_at(self, indices):
                batch = self._frames[indices].clone()
                if indices[0] > 0:
                    # Force a non-contiguous view on later chunks to test fallback.
                    non_contig = (
                        batch.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
                    )
                    assert not non_contig.is_contiguous()
                    return SimpleNamespace(data=non_contig)
                return SimpleNamespace(data=batch)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(
                video_decoder,
                "VideoDecoder",
                lambda src, **kw: _NonContiguousChunkDecoder(frames),
                create=True,
            ),
            patch.object(torch, "cat", wraps=torch.cat) as cat_spy,
            self._forbid_pin_memory(),
        ):
            wrapper = VideoDecoderWrapper(
                b"fake", device="cpu", num_decode_threads=2, num_ffmpeg_threads=1
            )
            out = wrapper.get_frames_as_tensor([0, 1, 2, 3, 4, 5])

        cat_spy.assert_called_once()
        self.assertTrue(torch.equal(out, frames))

    def test_cuda_path_preserves_legacy_decoder_count_and_skips_cpu_prealloc(self):
        frames = torch.from_numpy(_make_frames(16, 32, 48))
        recorded_kwargs = []

        def _fake_ctor(source, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            return _FakeTorchCodecDecoder(frames)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "VideoDecoder", _fake_ctor, create=True),
            patch.object(video_decoder, "_try_cuda_backend", return_value=True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(video_decoder.os, "cpu_count", return_value=32),
            patch.object(torch, "cat", wraps=torch.cat) as cat_spy,
        ):
            wrapper = VideoDecoderWrapper(b"fake", device="cuda")
            self.assertEqual(
                recorded_kwargs[-1], {"dimension_order": "NHWC", "device": "cuda:0"}
            )
            recorded_kwargs.clear()
            out = wrapper.get_frames_as_tensor(list(range(16)))
            self.assertTrue(torch.equal(out, frames))
            # CUDA keeps legacy up-to-16 decoders without CPU auto num_ffmpeg_threads.
            self.assertEqual(len(recorded_kwargs), 16)
            self.assertTrue(
                all("num_ffmpeg_threads" not in kw for kw in recorded_kwargs)
            )
            cat_spy.assert_called_once()

    @unittest.skipUnless(
        video_decoder._BACKEND == "torchcodec", "requires torchcodec backend"
    )
    def test_real_cpu_video_decode_default_auto_parity(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = str(Path(tmpdir) / "clip_auto_parity.mp4")
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc=duration=2:size=128x96:rate=8",
                        "-c:v",
                        "libx264",
                        "-g",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        mp4_path,
                    ],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError:
                self.skipTest("ffmpeg libx264 encoder is unavailable")

            indices = [0, 2, 4, 6, 8, 10, 12, 14]
            with VideoDecoderWrapper(
                mp4_path, device="cpu", num_decode_threads=1, num_ffmpeg_threads=1
            ) as ref_decoder:
                reference = ref_decoder.get_frames_as_tensor(indices)

            with (
                self._forbid_pin_memory(),
                patch.object(
                    torch,
                    "cat",
                    side_effect=AssertionError("expected lazy pre-allocated CPU path"),
                ),
            ):
                # Real upstream load_video() entry point (default auto CPU threading).
                with load_video(mp4_path, use_gpu=False) as auto_decoder:
                    actual = auto_decoder.get_frames_as_tensor(indices)
                    self.assertTrue(actual.is_contiguous())
                    self.assertFalse(actual.is_pinned())
                    self.assertTrue(torch.equal(actual, reference))

                for num_decoders, num_ffmpeg in ((4, 1), (2, 2), (2, 4)):
                    with VideoDecoderWrapper(
                        mp4_path,
                        device="cpu",
                        num_decode_threads=num_decoders,
                        num_ffmpeg_threads=num_ffmpeg,
                    ) as decoder:
                        actual = decoder.get_frames_as_tensor(indices)
                        self.assertTrue(actual.is_contiguous())
                        self.assertFalse(actual.is_pinned())
                        self.assertTrue(torch.equal(actual, reference))


if __name__ == "__main__":
    unittest.main()
