"""Processors must read loaded videos through VideoDecoderWrapper's API.

``load_video`` returns a ``VideoDecoderWrapper``. Ernie4.5-VL and NVILA still
called the decord reader API on it (``get_avg_fps``, ``get_batch``,
``asnumpy``), which the wrapper does not have, so every video request to those
models raised ``AttributeError``.
"""

import asyncio
import gc
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import Gemma4Processor, Gemma4VideoProcessor

from sglang.srt.configs.muse_glimmer_processing import MuseGlimmerVideoProcessor
from sglang.srt.multimodal.media_io import load_video
from sglang.srt.multimodal.processors import ernie45_vl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.gemma4 import Gemma4SGLangProcessor
from sglang.srt.utils import video_decoder
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _InMemoryVideo(VideoDecoderWrapper):
    """The wrapper's public API over in-memory NHWC uint8 frames."""

    def __init__(self, frames: np.ndarray | torch.Tensor, fps: float):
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
        return torch.as_tensor(self._frames[indices])


def _frames(num_frames: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (num_frames, height, width, 3), dtype=np.uint8)


class TestVideoDecoderWrapperCallers(CustomTestCase):
    def test_muse_glimmer_predecoded_array_views(self):
        """Reversing color channels or a single frame can leave negative strides."""
        processor = MuseGlimmerVideoProcessor(video_compression_ratio=4)
        frames = _frames(3, 112, 168)
        for view in (frames[..., ::-1], frames[:1][::-1]):
            with self.subTest(strides=view.strides):
                result = processor.preprocess_video(load_video(view, use_gpu=False))
                expected = processor.preprocess_video(view.copy())
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_ernie45_vl_preprocess_video(self):
        video = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)

        frames, metadata = asyncio.run(ernie45_vl.preprocess_video(video))

        num_frames, height, width, channels = frames.shape
        self.assertEqual((num_frames, channels), (16, 3))
        self.assertEqual((height % 28, width % 28), (0, 0))
        self.assertEqual(metadata["fps"], 8.0)
        self.assertEqual(metadata["total_num_frames"], 16)

    def test_gemma4_video_prompt_uses_source_timestamps(self):
        """NumPy and tensor frames must yield the same pixels and source timestamps."""
        frames = _frames(300, 48, 48)
        video = _InMemoryVideo(frames, fps=30.0)
        tensor_video = _InMemoryVideo(torch.from_numpy(frames), fps=30.0)
        processor = Gemma4SGLangProcessor.__new__(Gemma4SGLangProcessor)
        processor._processor = Gemma4Processor.__new__(Gemma4Processor)
        processor._processor.video_processor = Gemma4VideoProcessor(num_frames=4)
        processor._processor.boi_token = "<image>"
        processor._processor.video_token = "<frame>"
        processor._processor.eoi_token = "</image>"

        def render(_, videos, **kwargs):
            torch.testing.assert_close(videos[0], videos[1])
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
                "<video><video><video>", videos=[video, tensor_video, raw_frames]
            )

        source_times = ["00:00", "00:02", "00:05", "00:07"]
        self.assertEqual(
            timestamps,
            [source_times, source_times, ["00:00", "00:00", "00:00", "00:00"]],
        )


class TestQwenVLCpuFallback(CustomTestCase):
    """preprocess_video_sync retries decode and resize on CPU after GPU OOM."""

    def setUp(self):
        self.enterContext(patch.object(video_decoder, "_BACKEND", "torchcodec"))

    def _make_cuda_vr(self, device="cuda"):
        """A VideoDecoderWrapper-like object configured for CUDA that fails once."""
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        vr._source = b"fake-video-bytes"
        vr._tc_kwargs = {"dimension_order": "NHWC", "device": device}
        vr._num_decode_threads = 1
        return vr

    def _run(self, vr, flag):
        from sglang.srt.multimodal.qwen_vl_media_processing import (
            preprocess_video_sync,
        )

        return preprocess_video_sync(vr, retry_on_cpu_after_gpu_oom=flag)

    def _platforms_with_empty_cache(self, empty_cache):
        """Patch the module the retry helper reads. Its empty_cache goes
        through `platforms.current_platform`, whose real implementation is a
        no-op on CPU runners — the torch patch below it never fires."""
        return patch(
            "sglang.srt.multimodal.serving_preprocessing.platforms",
            SimpleNamespace(current_platform=SimpleNamespace(empty_cache=empty_cache)),
        )

    def test_async_cuda_decode_uses_io_worker_and_retries_on_cpu(self):
        """An indexed CUDA reader must use the GPU-aware I/O pool before CPU retry."""
        from sglang.srt.multimodal.processors.qwen_vl import preprocess_video
        from sglang.srt.runtime_context import get_resources

        vr = self._make_cuda_vr(device="cuda:1")
        other = self._make_cuda_vr(device="cpu")
        other._fps = 4.0

        def decode(indices):
            self.assertIs(threading.current_thread(), io_worker)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        def on_cpu():
            self.assertIs(threading.current_thread(), cpu_worker)
            return _InMemoryVideo(_frames(16, 28, 56), fps=8.0)

        vr.get_frames_as_tensor = decode
        vr.on_cpu = on_cpu
        with (
            ThreadPoolExecutor(max_workers=1) as io_executor,
            ThreadPoolExecutor(max_workers=1) as cpu_executor,
            get_resources().override(cpu_video_executor=cpu_executor),
        ):
            io_worker = io_executor.submit(threading.current_thread).result(timeout=3)
            cpu_worker = cpu_executor.submit(threading.current_thread).result(timeout=3)
            [(frames, metadata), (_, other_metadata)] = asyncio.run(
                preprocess_video(
                    [vr, other],
                    io_executor,
                    video_config={"nframes": 4},
                    retry_on_cpu_after_gpu_oom=True,
                )
            )

        self.assertEqual(frames.shape[0], 4)
        self.assertEqual(metadata["total_num_frames"], 16)
        self.assertEqual((metadata["fps"], other_metadata["fps"]), (8.0, 4.0))

    def test_async_cpu_retry_keeps_original_sampling(self):
        """A new FPS or frame count on reopen must not change frames or timestamps."""
        from sglang.srt.multimodal.processors.qwen_vl import preprocess_video

        io_executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        for count, fps in ((16, 4.0), (20, 8.0)):
            with self.subTest(count=count, fps=fps):
                vr = self._make_cuda_vr()
                vr.get_frames_as_tensor = Mock(
                    side_effect=torch.cuda.OutOfMemoryError()
                )
                vr.on_cpu = partial(_InMemoryVideo, _frames(count, 28, 56), fps=fps)
                expected_frames, expected_metadata = self._run(vr, True)
                [(frames, metadata)] = asyncio.run(
                    preprocess_video(
                        [vr],
                        io_executor,
                        video_config={},
                        retry_on_cpu_after_gpu_oom=True,
                    )
                )

                self.assertEqual((len(frames), metadata["duration"]), (4, 2.0))
                self.assertEqual(
                    (metadata["total_num_frames"], metadata["fps"]), (16, 8.0)
                )
                np.testing.assert_array_equal(
                    metadata["frames_indices"], [0, 5, 10, 15]
                )
                np.testing.assert_equal(metadata, expected_metadata)
                self.assertTrue(torch.equal(frames, expected_frames))

    def test_cancel_cpu_retries_queued_behind_regular_decodes(self):
        """CUDA failures must wait for CPU capacity and stay cancellable while queued."""
        from sglang.srt.multimodal.processors.qwen_vl import preprocess_video
        from sglang.srt.runtime_context import get_resources

        release = threading.Event()
        cpu_started = threading.Barrier(3, timeout=5)
        queued = threading.Event()
        retry_started = threading.Event()

        def busy_decode(indices):
            cpu_started.wait()
            if not release.wait(5):
                raise TimeoutError("CPU decode was not released")
            return torch.from_numpy(_frames(len(indices), 28, 56))

        def on_cpu():
            retry_started.set()
            return _InMemoryVideo(_frames(16, 28, 56), fps=8.0)

        cpu = [self._make_cuda_vr(device="cpu") for _ in range(2)]
        for vr in cpu:
            vr.get_frames_as_tensor = busy_decode
        cuda = [self._make_cuda_vr() for _ in range(4)]
        for vr in cuda:
            vr.get_frames_as_tensor = Mock(side_effect=torch.cuda.OutOfMemoryError())
            vr.on_cpu = on_cpu

        async def run():
            executor = get_resources().cpu_video_executor
            submit = executor.submit
            retries = []

            def track_retry(*args, **kwargs):
                future = submit(*args, **kwargs)
                retries.append(future)
                if len(retries) == len(cuda):
                    queued.set()
                return future

            normal = asyncio.create_task(preprocess_video(cpu, pool, video_config={}))
            try:
                await asyncio.to_thread(cpu_started.wait)
                with patch.object(executor, "submit", track_retry):
                    fallback = asyncio.create_task(
                        preprocess_video(
                            cuda, pool, video_config={}, retry_on_cpu_after_gpu_oom=True
                        )
                    )
                    self.assertTrue(await asyncio.to_thread(queued.wait, 2))
                self.assertFalse(retry_started.is_set())
                fallback.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(fallback, 2)
                self.assertTrue(all(future.cancelled() for future in retries))
            finally:
                release.set()
                await normal

        with ThreadPoolExecutor(max_workers=4) as pool:
            asyncio.run(run())
        self.assertFalse(retry_started.is_set())

    def test_decode_error_retries_on_cpu(self):
        """Retry fires for both OOM spellings and the NVDEC creation failure,
        on a bare "cuda" decoder and a pinned "cuda:N" one."""
        errors = (
            torch.cuda.OutOfMemoryError("CUDA out of memory"),
            RuntimeError("CUDA error: out of memory"),
            RuntimeError("Failed to create NVDEC decoder: 2"),
            RuntimeError("Failed to create video parser: 2"),
        )
        for device in ("cuda", "cuda:1"):
            for error in errors:
                with self.subTest(device=device, error=str(error)):
                    self._check_decode_error_retries_on_cpu(device, error)

    def _check_decode_error_retries_on_cpu(self, device, error):
        from sglang.srt.multimodal.qwen_vl_media_processing import _decode_frames

        vr = self._make_cuda_vr(device)
        calls = []

        def mock_decode(indices):
            calls.append(1)
            if len(calls) == 1:
                raise error
            return torch.from_numpy(_frames(16, 28, 56))

        vr.get_frames_as_tensor = mock_decode
        vr.on_cpu = Mock(return_value=_InMemoryVideo(_frames(16, 28, 56), fps=8.0))

        with patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"):
            # Driven directly: the retry only needs the wrapper's on_cpu, so
            # no factory patch is required here.
            video = _decode_frames(vr, [0, 1, 2], True)

        self.assertEqual(len(calls), 1)
        vr.on_cpu.assert_called_once_with()
        np.testing.assert_array_equal(video.numpy(), _frames(16, 28, 56)[[0, 1, 2]])

    def test_on_cpu_returns_a_new_cpu_wrapper(self):
        """on_cpu() builds an independent CPU wrapper, keeping the decode
        thread count; the caller owns and closes the result."""
        wrapper = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
        wrapper._source = b"video-bytes"
        wrapper._num_decode_threads = 4
        sentinel = object()

        built = []

        def fake_wrapper(source, device="cpu", num_decode_threads=0):
            built.append((source, device, num_decode_threads))
            return sentinel

        with patch.object(video_decoder, "VideoDecoderWrapper", fake_wrapper):
            result = wrapper.on_cpu()

        self.assertIs(result, sentinel)
        self.assertIsNot(result, wrapper)
        self.assertEqual(built, [(b"video-bytes", "cpu", 4)])

    def test_parallel_decode_failure_releases_the_other_chunks(self):
        """A failed parallel-decode chunk's reference cycle must not keep the
        successful chunks' results alive past the retry's empty_cache()."""
        # Automatic collection would eventually free the cycle anyway; keeping
        # it off makes the assertion pin the traceback release under test.
        gc.disable()
        self.addCleanup(gc.enable)
        vr = self._make_cuda_vr(device="cpu")
        refs = {}

        class _Frame:
            def __init__(self, index):
                self.index = index

        class _FakeDecoder:
            def __init__(self, *args, **kwargs):
                pass

            def get_frames_at(self, chunk):
                frames = []
                for index in chunk:
                    frame = _Frame(int(index))
                    if int(index) == 3:
                        raise RuntimeError("Failed to create NVDEC decoder: 2")
                    refs[int(index)] = weakref.ref(frame)
                    frames.append(frame)
                return SimpleNamespace(data=frames)

        def parallel_decode(indices):
            return VideoDecoderWrapper._parallel_decode(vr, indices, 4)

        vr.get_frames_as_tensor = parallel_decode
        vr.on_cpu = Mock(return_value=_InMemoryVideo(_frames(16, 28, 56), fps=8.0))

        from sglang.srt.multimodal.qwen_vl_media_processing import _decode_frames

        with (
            patch.object(VideoDecoderWrapper, "decodes_on_cuda", True),
            patch.object(video_decoder, "VideoDecoder", _FakeDecoder, create=True),
            # A MagicMock would record the failed exception in its call args
            # and pin the very references this test asserts are released.
            patch(
                "sglang.srt.multimodal.qwen_vl_media_processing.logger",
                SimpleNamespace(warning=lambda *args, **kwargs: None),
            ),
        ):
            video = _decode_frames(vr, list(range(8)), True)

        np.testing.assert_array_equal(
            video.numpy(), _frames(16, 28, 56)[list(range(8))]
        )
        self.assertTrue(all(ref() is None for ref in refs.values()))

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

    def test_decode_error_decord_backend(self):
        vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
        vr.get_frames_as_tensor = lambda idx: (_ for _ in ()).throw(
            RuntimeError("corrupted video")
        )
        with (
            patch.object(video_decoder, "_BACKEND", "decord"),
            self.assertRaises(RuntimeError),
        ):
            self._run(vr, True)

    def test_decode_error_non_memory_re_raises(self):
        """A CUDA decoder's non-memory failure re-raises without the wasted
        cleanup and CPU decode: a corrupt video fails the same way there."""
        from sglang.srt.multimodal.qwen_vl_media_processing import _decode_frames

        vr = self._make_cuda_vr()
        decode_calls = []

        def mock_decode(indices):
            decode_calls.append(1)
            raise RuntimeError("Invalid data found when processing input")

        vr.get_frames_as_tensor = mock_decode
        vr.on_cpu = Mock()

        with patch("torch.cuda.empty_cache") as empty_cache:
            with self.assertRaises(RuntimeError) as caught:
                _decode_frames(vr, [0, 1, 2], True)

        self.assertIn("Invalid data", str(caught.exception))
        self.assertEqual(len(decode_calls), 1)
        vr.on_cpu.assert_not_called()
        empty_cache.assert_not_called()

    def test_sticky_cuda_error_keeps_the_decode_failure(self):
        """When empty_cache raises its own error on a sticky CUDA failure, the
        decode failure is raised with the cache error as its cause."""
        from sglang.srt.multimodal.qwen_vl_media_processing import _decode_frames

        vr = self._make_cuda_vr()
        vr.get_frames_as_tensor = lambda idx: (_ for _ in ()).throw(
            RuntimeError("Failed to create NVDEC decoder: 2")
        )

        with (
            patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"),
            patch(
                "torch.cuda.empty_cache",
                side_effect=RuntimeError("CUDA error: unspecified device failure"),
            ) as empty_cache,
        ):
            with self.assertRaises(RuntimeError) as caught:
                _decode_frames(vr, [0, 1, 2], True)

        empty_cache.assert_called_once()
        self.assertIn("NVDEC", str(caught.exception))
        self.assertIn("unspecified device failure", str(caught.exception.__cause__))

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
                vr.on_cpu = Mock(return_value=_InMemoryVideo(frames, fps=8.0))
            return vr

        videos = [make_vr(True), make_vr(False), make_vr(False)]
        with patch("sglang.srt.multimodal.qwen_vl_media_processing.logger"):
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

    def test_resize_oom_retries_on_cpu(self):
        """A GPU resize OOM redoes the already-resized frames on CPU."""
        import torchvision.transforms.functional as TF

        from sglang.srt.multimodal.qwen_vl_media_processing import _resize_frames

        video = Mock(
            spec=torch.Tensor,
            device=torch.device("cuda"),
            shape=(16, 3, 224, 224),
        )
        cpu_video = Mock(spec=torch.Tensor, device=torch.device("cpu"))
        video.cpu.return_value = cpu_video
        resized = torch.zeros(16, 3, 224, 224)
        resize_inputs = []

        def fake_resize(tensor, size, **kw):
            resize_inputs.append(tensor)
            if len(resize_inputs) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return resized

        empty_cache = Mock()
        with (
            patch.object(TF, "resize", side_effect=fake_resize),
            self._platforms_with_empty_cache(empty_cache),
        ):
            result = _resize_frames(video, [224, 224], True)

        # The retry reruns the resize on the CPU copy; the helper empties the
        # platform cache before run_on_cpu.
        self.assertEqual(resize_inputs, [video, cpu_video])
        self.assertIs(result, resized)
        video.cpu.assert_called_once_with()
        empty_cache.assert_called()

    def test_float_cast_oom_falls_back_to_cpu(self):
        """A cast OOM redoes the cast on the CPU copy of the resized frames,
        also when the OOM comes as a plain RuntimeError from a CUDA call."""
        import torchvision.transforms.functional as TF

        from sglang.srt.multimodal.qwen_vl_media_processing import (
            preprocess_qwen3_vl_video_sync,
        )

        for error in (
            torch.cuda.OutOfMemoryError("CUDA out of memory"),
            RuntimeError("CUDA error: out of memory"),
        ):
            with self.subTest(error=type(error).__name__):
                vr = _InMemoryVideo(_frames(16, 28, 56), fps=8.0)
                gpu_resized = Mock(
                    spec=torch.Tensor,
                    device=torch.device("cuda"),
                    shape=(4, 3, 224, 224),
                )
                cpu_frames = Mock(spec=torch.Tensor, device=torch.device("cpu"))
                gpu_resized.cpu.return_value = cpu_frames
                gpu_resized.float.side_effect = error
                final = torch.zeros(4, 3, 224, 224, dtype=torch.float32)
                cpu_frames.float.return_value = final
                resize_inputs = []

                def fake_resize(tensor, size, **kw):
                    resize_inputs.append(tensor)
                    return gpu_resized

                empty_cache = Mock()
                with (
                    patch.object(TF, "resize", side_effect=fake_resize),
                    self._platforms_with_empty_cache(empty_cache),
                ):
                    video, metadata = preprocess_qwen3_vl_video_sync(
                        vr,
                        image_factor=28,
                        video_config={},
                        retry_on_cpu_after_gpu_oom=True,
                    )

                # The resize ran once on the decoded frames; the float cast
                # OOM'd on GPU and the helper redid it on the CPU copy of the
                # resized frames.
                self.assertEqual(len(resize_inputs), 1)
                self.assertEqual(resize_inputs[0].device.type, "cpu")
                gpu_resized.float.assert_called()
                gpu_resized.cpu.assert_called_once_with()
                cpu_frames.float.assert_called_once_with()
                self.assertIs(video, final)
                self.assertEqual(metadata["fps"], 8.0)
                self.assertTrue(empty_cache.called)

    def test_gpu_video_resizes_a_chunk_of_frames_at_a_time(self):
        """A long GPU video resizes in chunks to the same frames; a CPU one whole."""
        import torchvision.transforms.functional as TF

        from sglang.srt.multimodal import qwen_vl_media_processing
        from sglang.srt.multimodal.qwen_vl_media_processing import _resize_frames

        chunk_frames = qwen_vl_media_processing._GPU_RESIZE_CHUNK_FRAMES
        frames = torch.randint(
            0, 256, (2 * chunk_frames + 5, 3, 40, 56), dtype=torch.uint8
        )
        gpu_video = Mock(
            spec=torch.Tensor, device=torch.device("cuda"), shape=frames.shape
        )
        gpu_video.split.side_effect = frames.split
        kwargs = dict(interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
        expected = TF.resize(frames, [28, 42], **kwargs)
        real_resize = TF.resize
        batch_sizes = []

        def recording_resize(tensor, size, **kw):
            batch_sizes.append(tensor.shape[0])
            return real_resize(tensor, size, **kw)

        with patch.object(TF, "resize", side_effect=recording_resize):
            for video, sizes in (
                (gpu_video, [chunk_frames, chunk_frames, 5]),
                (frames, [len(frames)]),
            ):
                batch_sizes.clear()
                with self.subTest(device=video.device.type):
                    result = _resize_frames(video, [28, 42], True, **kwargs)
                    self.assertTrue(torch.equal(result, expected))
                    self.assertEqual(batch_sizes, sizes)

    def test_resize_oom_flag_off(self):
        """Without the flag an OOM propagates: no CPU copy, no empty_cache."""
        import torchvision.transforms.functional as TF

        from sglang.srt.multimodal.qwen_vl_media_processing import _resize_frames

        video = Mock(
            spec=torch.Tensor,
            device=torch.device("cuda"),
            shape=(16, 3, 224, 224),
        )

        def fake_resize(tensor, size, **kw):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        empty_cache = Mock()
        with (
            patch.object(TF, "resize", side_effect=fake_resize),
            self._platforms_with_empty_cache(empty_cache),
        ):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                _resize_frames(video, [224, 224], False)

        video.cpu.assert_not_called()
        empty_cache.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
