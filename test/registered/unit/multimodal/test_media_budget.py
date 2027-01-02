"""Check media accounting across source types and worker threads."""

import asyncio
import base64
import gc
import io
import logging
import sys
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, PngImagePlugin

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import (
    MediaBudgetExceeded,
    MediaThreadPool,
    media_budget,
    wait_for_all,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import MultimodalProcessorMixin
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _image_bytes(fmt="PNG"):
    image = io.BytesIO()
    Image.new("RGB", (8, 8), "navy").save(image, format=fmt)
    return image.getvalue()


def test_request_budget_spans_threads_and_source_forms(tmp_path):
    data = _image_bytes()
    path = tmp_path / "image with spaces.png"
    path.write_bytes(data)
    inline = "data:image/png;base64," + base64.b64encode(data).decode()
    with MediaThreadPool(2) as pool:
        with media_budget(2 * len(data)):
            futures = [
                pool.submit(media_io.get_image_bytes, src)
                for src in (inline, path.as_uri(), data)
            ]
            successes = [f.result() for f in futures if f.exception() is None]
            assert successes == [data, data]
            assert (
                sum(isinstance(f.exception(), MediaBudgetExceeded) for f in futures)
                == 1
            )
        with media_budget(len(data)):
            assert pool.submit(media_io.get_image_bytes, data).result() == data


def test_local_video_is_charged_once_by_each_loader(tmp_path):
    path = tmp_path / "fixture.mp4"
    content = b"fixture media"
    path.write_bytes(content)
    with media_budget(len(content)) as budget:
        assert media_io.get_video_bytes(path.as_uri()) == content
        assert budget.remaining == 0
    with media_budget(len(content)) as budget:
        assert media_io._normalize_video_input(path.as_uri()) == str(path)
        assert budget.remaining == 0


@pytest.mark.parametrize("pil_input", [False, True])
def test_image_pixel_limit_precedes_pil_decode(monkeypatch, pil_input):
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_PIXELS", "63")
    data = _image_bytes()
    src = Image.open(io.BytesIO(data)) if pil_input else data
    monkeypatch.setattr(
        PngImagePlugin.PngImageFile,
        "load",
        Mock(side_effect=AssertionError("image pixels were decoded before the limit")),
    )

    with pytest.raises(MediaBudgetExceeded, match="63 pixel limit"):
        media_io.load_image(src, gpu_image_decode=False)


def test_request_image_pixel_limit_spans_worker_threads(monkeypatch):
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS", "64")
    data = _image_bytes()
    inline = "data:image/png;base64," + base64.b64encode(data).decode()
    readers_ready = Barrier(2, timeout=5)

    def decode(src):
        readers_ready.wait()
        return media_io.load_image(src, gpu_image_decode=False)

    with MediaThreadPool(2) as pool:
        with media_budget(2 * len(data)):
            futures = [pool.submit(decode, src) for src in (data, inline)]
            failures = [f.exception() for f in futures if f.exception() is not None]
            assert len(failures) == 1
            assert isinstance(failures[0], MediaBudgetExceeded)
            assert "request pixel budget" in str(failures[0])
            assert next(
                f.result()[0] for f in futures if f.exception() is None
            ).size == (
                8,
                8,
            )
        with media_budget(len(data)):
            assert pool.submit(media_io.load_image, data, False).result()[0].size == (
                8,
                8,
            )


def test_pixel_limit_client_error_keeps_the_reason(monkeypatch):
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_PIXELS", "63")
    inline = "data:image/png;base64," + base64.b64encode(_image_bytes()).decode()

    with pytest.raises(ValueError, match="63 pixel limit") as error:
        MultimodalProcessorMixin._load_single_item(inline, Modality.IMAGE)
    assert inline not in str(error.value)


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_device_decode_charges_once_when_falling_back(monkeypatch, device):
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS", "64")
    monkeypatch.setattr(media_io, "is_jpeg_with_cuda", lambda *_: device == "cuda")
    monkeypatch.setattr(media_io, "is_npu", lambda: device == "npu")
    if device == "cuda":
        decoder = Mock(side_effect=ValueError("use Pillow fallback"))
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.utils.nvjpeg_decoder",
            SimpleNamespace(decode_jpeg_with_fancy_upsampling=decoder),
        )
        mode = "nvjpeg_fancy"
    else:
        decoder = Mock(return_value=None)
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.hardware_backend.npu.jpeg",
            SimpleNamespace(decode_jpeg=decoder),
        )
        mode = True
    data = _image_bytes("JPEG")

    with media_budget(2 * len(data)):
        assert media_io.load_image(data, mode)[0].size == (8, 8)
        with pytest.raises(MediaBudgetExceeded, match="request pixel budget"):
            media_io.load_image(data, mode)
    decoder.assert_called_once()


def test_disabled_pixel_limits_do_not_open_pillow_for_device_decode(monkeypatch):
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_PIXELS", "0")
    monkeypatch.setenv("SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS", "0")
    monkeypatch.setattr(media_io, "is_jpeg_with_cuda", lambda *_: True)
    decoded = object()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.nvjpeg_decoder",
        SimpleNamespace(decode_jpeg_with_fancy_upsampling=lambda _: decoded),
    )
    data = _image_bytes("JPEG")
    monkeypatch.setattr(Image, "open", Mock(side_effect=AssertionError))

    assert media_io.load_image(data, "nvjpeg_fancy")[0] is decoded


@pytest.mark.parametrize("backend", ["soundfile", "torchcodec"])
def test_ordinary_pcm_has_a_decoded_sample_budget(monkeypatch, backend):
    import numpy as np
    import soundfile as sf

    from sglang.srt.multimodal import media_budget as budget_module

    stream = io.BytesIO()
    sf.write(stream, np.zeros((64, 2), dtype="float32"), 16000, format="WAV")
    payload = stream.getvalue()
    monkeypatch.setattr(media_io, "_BACKEND", backend)

    def limit(n):
        monkeypatch.setattr(media_io, "MAX_DECODED_BYTES", n)
        monkeypatch.setattr(budget_module, "MAX_DECODED_BYTES", n)

    limit(4096)
    assert media_io.load_audio(payload, sr=16000, mono=False).shape == (64, 2)
    limit(128)
    with pytest.raises(MediaBudgetExceeded):
        media_io.load_audio(payload, sr=16000, mono=False)


def test_wait_for_all_resumes_the_caller_once_for_many_inputs():
    """Awaiting media futures one at a time cost a request two event-loop turns
    per input, and each turn waits behind every other request's work."""

    async def turns_until_resumed():
        futures = [Future() for _ in range(8)]
        waiter = asyncio.create_task(wait_for_all(futures))
        await asyncio.sleep(0)
        for index, future in enumerate(futures):
            future.set_result(index)
        turns = 0
        while not waiter.done():
            turns += 1
            await asyncio.sleep(0)
        return turns

    assert asyncio.run(turns_until_resumed()) <= 2


def test_wait_for_all_resumes_once_an_input_fails():
    """A failed input is reported without waiting for a slow one still loading."""

    async def resumed_before_the_slow_input(fail_first):
        failed, slow = Future(), Future()
        if fail_first:
            failed.set_exception(ValueError("bad image"))
        waiter = asyncio.create_task(wait_for_all([slow, failed]))
        await asyncio.sleep(0)
        if not fail_first:
            failed.set_exception(ValueError("bad image"))
        await asyncio.wait_for(waiter, timeout=5)
        return not slow.done()

    for fail_first in (True, False):
        assert asyncio.run(resumed_before_the_slow_input(fail_first))


class _FailsRightAfterFirstCheck(Future):
    def __init__(self):
        super().__init__()
        self._checked = False

    def done(self):
        done = super().done()
        if not self._checked:
            self._checked = True
            self.set_exception(ValueError("bad image"))
        return done


def test_wait_for_all_resumes_when_an_input_fails_between_its_checks():
    """An input that fails right after the wait first sees it unfinished still wakes it."""

    async def wait():
        failing, slow = _FailsRightAfterFirstCheck(), Future()
        await asyncio.wait_for(wait_for_all([failing, slow]), timeout=5)
        return failing.exception() is not None and not slow.done()

    assert asyncio.run(wait())


def test_cancelled_wait_cancels_media_work_that_has_not_started():
    async def cancel_while_queued(pool, release):
        running = pool.submit(release.wait)
        queued = pool.submit(lambda: None)
        waiter = asyncio.create_task(wait_for_all([running, queued]))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        release.set()
        return running, queued

    release = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        running, queued = asyncio.run(cancel_while_queued(pool, release))
    assert queued.cancelled()
    assert running.result() is True


def test_cancelled_wait_does_not_wake_a_closed_loop(caplog):
    running = Future()
    assert running.set_running_or_notify_cancel()

    async def cancel_wait():
        waiter = asyncio.create_task(wait_for_all([running]))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

    asyncio.run(cancel_wait())
    with caplog.at_level(logging.ERROR, logger="concurrent.futures"):
        running.set_result(None)
    assert not caplog.records


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_run_to_completion_resumes_a_cancelled_caller_after_the_running_job():
    """A cancelled caller's cleanup must not run while the worker still holds its inputs."""
    started, release, events = threading.Event(), threading.Event(), []

    def job():
        started.set()
        release.wait(5)
        events.append("job returned")

    async def cancel_while_running():
        with MediaThreadPool(1) as pool:
            caller = asyncio.create_task(pool.run_to_completion(job))
            while not started.is_set():
                await asyncio.sleep(0.005)
            caller.cancel()
            await asyncio.sleep(0.05)
            events.append("caller resumed" if caller.done() else "caller waiting")
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await caller

    asyncio.run(cancel_while_running())
    assert events == ["caller waiting", "job returned"]


def test_run_to_completion_frees_a_failed_jobs_frames_without_the_cycle_collector():
    """A worker error must not keep the failed job's locals, such as decoded
    frames, alive until a cyclic collection: the caller's slot is free by then."""
    refs = []

    class Frames:
        pass

    def decode_then_fail():
        frames = Frames()
        refs.append(weakref.ref(frames))
        raise ValueError("unsupported aspect ratio")

    async def run():
        with MediaThreadPool(1) as pool:
            try:
                await pool.run_to_completion(decode_then_fail)
            except ValueError:
                pass

    gc.disable()
    try:
        asyncio.run(run())
        assert refs[0]() is None
    finally:
        gc.enable()


def test_run_to_completion_drops_a_queued_job_when_cancelled():
    started, release, ran = threading.Event(), threading.Event(), []

    def busy():
        started.set()
        release.wait(5)

    async def cancel_while_queued():
        with MediaThreadPool(1) as pool:
            pool.submit(busy)
            while not started.is_set():
                await asyncio.sleep(0.005)
            caller = asyncio.create_task(pool.run_to_completion(ran.append, "queued"))
            await asyncio.sleep(0.01)
            caller.cancel()
            # the caller does not wait for the busy worker
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(caller, 1)
            release.set()

    asyncio.run(cancel_while_queued())
    assert ran == []
