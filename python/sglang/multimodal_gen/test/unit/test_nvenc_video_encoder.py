# SPDX-License-Identifier: Apache-2.0
"""A warm output and a different resolution must keep separate NVENC sessions."""

import gc
import importlib.util
import io
import os
import tempfile
import threading
import unittest
import weakref
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase


@lru_cache(maxsize=4)
def _minimal_h264_headers(width: int = 16, height: int = 16, fps: int = 24) -> bytes:
    import av
    import numpy as np

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="h264") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(
            np.zeros((height, width, 3), dtype=np.uint8), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


class _FakeNvencStream:
    def synchronize(self) -> None:
        pass


def _make_fake_nvenc_session(
    headers: bytes, *, width: int = 16, height: int = 16, fps: int = 24
) -> SimpleNamespace:
    class _FakeMuxer:
        def SetUniformPtsIncrement(self, inc: int) -> None:
            pass

        def MuxVideoPacket(self, *args, **kwargs) -> None:
            pass

        def Finalize(self) -> None:
            pass

    class _FakeNvc:
        def GetMediaFormat(self, path: str) -> str:
            return "mp4"

        def FFmpegMuxer(self, **kwargs) -> _FakeMuxer:
            return _FakeMuxer()

    return SimpleNamespace(
        key=(0, width, height, fps, 25),
        nvc=_FakeNvc(),
        stream=_FakeNvencStream(),
        encoder=SimpleNamespace(GetSequenceParams=lambda: headers),
        frame_count=0,
    )


@contextmanager
def patch_cpu_nvenc_cuda():
    """Yield the active test device, patching CUDA event/stream hooks only on CPU."""
    if torch.cuda.is_available():
        yield torch.device("cuda", 0)
        return
    with (
        mock.patch.object(
            torch.cuda,
            "Event",
            side_effect=lambda: SimpleNamespace(record=lambda _stream: None),
        ),
        mock.patch.object(
            torch.cuda,
            "current_stream",
            return_value=_FakeNvencStream(),
        ),
    ):
        yield torch.device("cpu")


def create_test_nvenc_encoder(
    path: str | Path,
    *,
    max_queued_frames: int,
    width: int = 16,
    height: int = 16,
    fps: int = 24,
):
    """Construct a real NvencVideoEncoder backed by a fake NVENC session."""
    from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
        NvencVideoEncoder,
    )

    session = _make_fake_nvenc_session(
        _minimal_h264_headers(width=width, height=height, fps=fps),
        width=width,
        height=height,
        fps=fps,
    )
    if torch.cuda.is_available():
        return NvencVideoEncoder(
            str(path),
            session,
            cache_hit=False,
            max_queued_frames=max_queued_frames,
        )
    with mock.patch.object(torch, "device", return_value=torch.device("cpu")):
        return NvencVideoEncoder(
            str(path),
            session,
            cache_hit=False,
            max_queued_frames=max_queued_frames,
        )


class TestNvencAvailability(CustomTestCase):
    def test_explicit_encoding_settings_do_not_probe_nvenc(self):
        from sglang.multimodal_gen.runtime.postprocess.video import nvenc

        with mock.patch.object(nvenc, "supports_nvenc") as probe:
            for override in ({"x264_preset": "fast"}, {"output_compression": 100}):
                with self.subTest(override=override):
                    self.assertIsNone(
                        nvenc.NvencVideoEncoder.open(
                            "out.mp4",
                            device=torch.device("cuda"),
                            width=64,
                            height=64,
                            fps=8,
                            num_frames=2,
                            **override,
                        )
                    )
            probe.assert_not_called()

    def test_h264_encoder_capability_controls_nvenc(self):
        """A GPU without an H.264 encoder must fall back even when CUDA is available."""
        from sglang.multimodal_gen.runtime.postprocess.video import nvenc

        # The fake binding deliberately ignores its ordinal, like version 2.2.3.
        # A successful probe must choose the device via the child's environment.
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "PyNvVideoCodec.py").write_text(
                "import os\n"
                "def GetEncoderCaps(ordinal, codec):\n"
                "    assert ordinal == 0 and codec == 'h264'\n"
                "    device = os.environ['CUDA_VISIBLE_DEVICES']\n"
                "    if device == 'GPU-broken':\n"
                "        raise RuntimeError('encoder session unavailable')\n"
                "    return {'num_encoder_engines': int(device in ('GPU-capable', 'GPU-second'))}\n"
            )
            self.addCleanup(nvenc._device_has_nvenc.cache_clear)
            nvenc._device_has_nvenc.cache_clear()
            with (
                mock.patch.dict(
                    os.environ,
                    PYTHONPATH=directory,
                    CUDA_VISIBLE_DEVICES="GPU-capable,GPU-unsupported,GPU-broken,GPU-second",
                ),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
            ):
                self.assertTrue(nvenc.supports_nvenc(torch.device("cuda:0")))
                self.assertFalse(nvenc.supports_nvenc(torch.device("cuda:1")))
                self.assertFalse(nvenc.supports_nvenc(torch.device("cuda:2")))
                self.assertTrue(nvenc.supports_nvenc(torch.device("cuda:3")))


class TestNvencAbortSerialization(CustomTestCase):
    """Concurrent and post-abort write/close calls must never overlap NVENC teardown."""

    def test_write_and_close_during_abort_do_not_overlap_worker(self):
        """write()/close() during NVENC abort must fail closed instead of running inline."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "abort_race.mp4")
            path.write_bytes(b"partial")
            with patch_cpu_nvenc_cuda() as device:
                encoder = create_test_nvenc_encoder(path, max_queued_frames=4)
                worker_entered = threading.Event()
                release_worker = threading.Event()
                shutdown_entered = threading.Event()
                guard = threading.Lock()
                active = 0
                max_active = 0
                write_calls = 0

                def tracked_write_frames(frames, ready=None):
                    nonlocal active, max_active, write_calls
                    with guard:
                        active += 1
                        write_calls += 1
                        max_active = max(max_active, active)
                        is_first = write_calls == 1
                    try:
                        if is_first:
                            worker_entered.set()
                            if not release_worker.wait(5.0):
                                raise TimeoutError("NVENC worker was not released")
                    finally:
                        with guard:
                            active -= 1

                encoder._write_frames = tracked_write_frames
                orig_shutdown = encoder._executor.shutdown

                def tracked_shutdown(*args, **kwargs):
                    shutdown_entered.set()
                    return orig_shutdown(*args, **kwargs)

                with mock.patch.object(
                    encoder._executor, "shutdown", side_effect=tracked_shutdown
                ):
                    encoder.write(torch.zeros((3, 1, 16, 16), device=device))
                    self.assertTrue(worker_entered.wait(5.0))

                    abort_thread = threading.Thread(target=encoder.abort)
                    abort_thread.start()
                    try:
                        self.assertTrue(shutdown_entered.wait(5.0))
                        with self.assertRaisesRegex(RuntimeError, "closed"):
                            encoder.write(torch.ones((3, 1, 16, 16), device=device))
                        with self.assertRaisesRegex(RuntimeError, "closed"):
                            encoder.close()
                    finally:
                        release_worker.set()
                        abort_thread.join(5.0)

                    self.assertFalse(abort_thread.is_alive())
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        encoder.write(torch.ones((3, 1, 16, 16), device=device))

            self.assertEqual(write_calls, 1)
            self.assertEqual(max_active, 1)
            self.assertIsNone(encoder._session)
            self.assertIsNone(encoder._muxer)
            self.assertFalse(path.exists())

    def test_backpressured_write_wakes_and_releases_chunks_without_gc_on_abort(self):
        """Worker abort failure waking a backpressured write() must not pin chunks or encoder."""
        was_gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory, "backpressure_abort.mp4")
                path.write_bytes(b"partial")
                with patch_cpu_nvenc_cuda() as device, ExitStack() as stack:
                    encoder = create_test_nvenc_encoder(path, max_queued_frames=1)
                    encoder_ref = weakref.ref(encoder)
                    worker_entered = threading.Event()
                    release_worker = threading.Event()
                    shutdown_entered = threading.Event()
                    await_entered = threading.Event()
                    write_calls = 0

                    def held_write_frames(frames, ready=None):
                        nonlocal write_calls
                        write_calls += 1
                        worker_entered.set()
                        if not release_worker.wait(5.0):
                            raise TimeoutError("NVENC worker was not released")
                        raise RuntimeError("NVENC video encoder is closed")

                    orig_shutdown = encoder._executor.shutdown

                    def tracked_shutdown(*args, _orig=orig_shutdown, **kwargs):
                        shutdown_entered.set()
                        return _orig(*args, **kwargs)

                    orig_await = encoder._await_future

                    def tracked_await(future, _orig=orig_await):
                        await_entered.set()
                        return _orig(future)

                    encoder._write_frames = held_write_frames
                    encoder._await_future = tracked_await
                    stack.enter_context(
                        mock.patch.object(
                            encoder._executor,
                            "shutdown",
                            side_effect=tracked_shutdown,
                        )
                    )
                    del orig_shutdown, orig_await, tracked_shutdown, tracked_await
                    del held_write_frames

                    c1 = torch.zeros((3, 1, 16, 16), device=device)
                    c1_ref = weakref.ref(c1)
                    encoder.write(c1)
                    del c1
                    self.assertTrue(worker_entered.wait(5.0))

                    writer_errors: list[BaseException] = []
                    c2_refs: list[weakref.ReferenceType[torch.Tensor]] = []

                    def submit_second(target_encoder) -> None:
                        c2 = torch.ones((3, 1, 16, 16), device=device)
                        c2_refs.append(weakref.ref(c2))
                        try:
                            target_encoder.write(c2)
                        except BaseException as exc:
                            writer_errors.append(exc)
                        finally:
                            del c2

                    writer_thread = threading.Thread(
                        target=submit_second, args=(encoder,)
                    )
                    writer_thread.start()
                    self.assertTrue(await_entered.wait(5.0))

                    abort_thread = threading.Thread(target=encoder.abort)
                    abort_thread.start()
                    try:
                        self.assertTrue(shutdown_entered.wait(5.0))
                    finally:
                        release_worker.set()
                        writer_thread.join(5.0)
                        abort_thread.join(5.0)

                    self.assertFalse(writer_thread.is_alive())
                    self.assertFalse(abort_thread.is_alive())
                    self.assertEqual(len(writer_errors), 1)
                    self.assertIsInstance(writer_errors[0], RuntimeError)
                    self.assertEqual(write_calls, 1)

                    writer_errors.clear()
                    del writer_thread, abort_thread
                    del encoder._write_frames, encoder._await_future, encoder
                    self.assertIsNone(c1_ref())
                    self.assertIsNone(c2_refs[0]())
                    self.assertIsNone(encoder_ref())
                self.assertFalse(path.exists())
        finally:
            if was_gc_enabled:
                gc.enable()


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("PyNvVideoCodec"),
    "requires CUDA and PyNvVideoCodec",
)
class TestNvencVideoEncoder(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
            supports_nvenc,
        )

        if not supports_nvenc(torch.device("cuda", torch.cuda.current_device())):
            self.skipTest("requires H.264 NVENC")

    def test_warmup_cache_hits_by_resolution(self):
        import av

        from sglang.multimodal_gen.runtime.postprocess.video import nvenc

        with nvenc._cache_lock:
            nvenc._idle_sessions.clear()
        device = torch.device("cuda", torch.cuda.current_device())
        cases = (
            (832, 480, False),
            (640, 360, False),
            (832, 480, True),
        )
        try:
            with tempfile.TemporaryDirectory() as directory:
                for index, (width, height, expected_hit) in enumerate(cases):
                    path = Path(directory, f"video_{index}.mp4")
                    frames = torch.full(
                        (3, 4, height, width),
                        index / 5,
                        dtype=torch.float32,
                        device=device,
                    )
                    encoder = nvenc.NvencVideoEncoder.open(
                        str(path),
                        device=device,
                        height=height,
                        width=width,
                        fps=24,
                        num_frames=4,
                    )
                    self.assertIsNotNone(encoder)
                    self.assertEqual(encoder.cache_hit, expected_hit)
                    try:
                        encoder.write(frames)
                        encoder.close()
                    except BaseException:
                        encoder.abort()
                        raise
                    with av.open(str(path)) as container:
                        stream = container.streams.video[0]
                        decoded = list(container.decode(video=0))
                        self.assertEqual((stream.width, stream.height), (width, height))
                        self.assertEqual(len(decoded), 4)
                        self.assertEqual(decoded[0].pts, 0)
                        self.assertTrue(decoded[0].key_frame)
                        self.assertAlmostEqual(
                            float(stream.duration * stream.time_base), 4 / 24
                        )
        finally:
            with nvenc._cache_lock:
                nvenc._idle_sessions.clear()

    def test_streamed_write_returns_while_nvenc_worker_is_busy(self):
        """Frame submission returns before the NVENC worker finishes."""
        import av

        from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
            NvencVideoEncoder,
        )

        device = torch.device("cuda", torch.cuda.current_device())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "overlapped.mp4")
            encoder = NvencVideoEncoder.open(
                str(path),
                device=device,
                height=256,
                width=256,
                fps=24,
                num_frames=4,
                max_queued_frames=4,
            )
            self.assertIsNotNone(encoder)
            started = threading.Event()
            release = threading.Event()
            original = encoder._write_frames

            def held_write(frames, ready):
                started.set()
                if not release.wait(5):
                    raise TimeoutError("NVENC worker was not released")
                return original(frames, ready)

            encoder._write_frames = held_write
            errors = []

            def submit_frames():
                try:
                    frames = torch.full((3, 4, 256, 256), 0.5, device=device)
                    encoder.write(frames)
                except BaseException as exc:
                    errors.append(exc)

            producer = threading.Thread(target=submit_frames)
            producer.start()
            try:
                self.assertTrue(started.wait(5))
                producer.join(timeout=0.25)
                self.assertFalse(producer.is_alive())
            finally:
                release.set()
                producer.join(timeout=5)
            self.assertEqual(errors, [])
            encoder.close()
            with av.open(str(path)) as container:
                frames = list(container.decode(video=0))
                self.assertEqual(len(frames), 4)
                self.assertAlmostEqual(
                    frames[0].to_ndarray(format="rgb24").mean(), 128, delta=12
                )

    def test_separate_audio_mux_timing(self):
        """Measure the extra audio pass while checking both saved MP4s retain A/V."""
        import json
        import statistics
        import time

        import av
        import numpy as np

        from sglang.multimodal_gen.runtime.postprocess.video import (
            encoder as video_encoder,
        )
        from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
            NvencVideoEncoder,
        )

        if video_encoder.scipy_wavfile is None:
            self.skipTest("requires scipy to mux audio")

        device = torch.device("cuda", torch.cuda.current_device())
        width, height, fps, num_frames = 640, 352, 30, 90
        x = torch.linspace(0, 1, width, device=device)[None, None, None, :]
        y = torch.linspace(0, 1, height, device=device)[None, None, :, None]
        t = torch.arange(num_frames, device=device)[None, :, None, None] / num_frames
        frames = torch.cat(
            [
                ((x + t) % 1).expand(1, num_frames, height, width),
                ((y + t / 2) % 1).expand(1, num_frames, height, width),
                (((x + y) / 2 + t / 3) % 1),
            ],
            dim=0,
        ).contiguous()
        sample_rate = 24000
        samples = np.arange(sample_rate * num_frames // fps, dtype=np.float32)
        audio = (0.2 * np.sin(2 * np.pi * 440 * samples / sample_rate)).astype(
            np.float32
        )

        def cpu_save(path):
            start = time.perf_counter()
            self.assertTrue(
                video_encoder._try_save_cuda_video_direct(
                    save_file_path=str(path),
                    sample=(frames, audio),
                    fps=fps,
                    audio_sample_rate=sample_rate,
                    output_compression=None,
                )
            )
            torch.cuda.synchronize(device)
            return {"total_s": time.perf_counter() - start}

        def nvenc_save(path):
            start = time.perf_counter()
            encoder = NvencVideoEncoder.open(
                str(path),
                device=device,
                height=height,
                width=width,
                fps=fps,
                num_frames=num_frames,
            )
            self.assertIsNotNone(encoder)
            try:
                encoder.write(frames)
                encoder.close()
            except BaseException:
                encoder.abort()
                raise
            torch.cuda.synchronize(device)
            encoded_s = time.perf_counter() - start
            video_encoder._maybe_mux_audio_into_mp4(
                save_file_path=str(path),
                audio=audio,
                frames=range(num_frames),
                fps=fps,
                audio_sample_rate=sample_rate,
            )
            return {
                "encode_s": encoded_s,
                "mux_s": time.perf_counter() - start - encoded_s,
                "total_s": time.perf_counter() - start,
            }

        with tempfile.TemporaryDirectory() as directory:
            for name, save in (("cpu", cpu_save), ("nvenc", nvenc_save)):
                save(Path(directory, f"{name}_warm.mp4"))
            timings = {"cpu": [], "nvenc": []}
            for round_index in range(3):
                order = ("cpu", "nvenc") if round_index != 1 else ("nvenc", "cpu")
                for name in order:
                    path = Path(directory, f"{name}_{round_index}.mp4")
                    timing = (cpu_save if name == "cpu" else nvenc_save)(path)
                    timings[name].append(timing)
                    with av.open(str(path)) as container:
                        self.assertEqual(len(container.streams.video), 1)
                        self.assertEqual(len(container.streams.audio), 1)
                        self.assertEqual(
                            sum(1 for _ in container.decode(video=0)), num_frames
                        )
                    with av.open(str(path)) as container:
                        self.assertGreater(
                            sum(frame.samples for frame in container.decode(audio=0)),
                            sample_rate * (num_frames / fps - 0.1),
                        )
            print(
                "AUDIO_MUX_TIMING "
                + json.dumps(
                    {
                        "shape": [num_frames, height, width],
                        "cpu_total_median_s": statistics.median(
                            sample["total_s"] for sample in timings["cpu"]
                        ),
                        "nvenc_encode_median_s": statistics.median(
                            sample["encode_s"] for sample in timings["nvenc"]
                        ),
                        "separate_mux_median_s": statistics.median(
                            sample["mux_s"] for sample in timings["nvenc"]
                        ),
                        "nvenc_total_median_s": statistics.median(
                            sample["total_s"] for sample in timings["nvenc"]
                        ),
                    },
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    unittest.main()
