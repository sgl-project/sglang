"""Check encoded-media accounting across source types and worker threads."""

import asyncio
import base64
import io
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import (
    MediaBudgetExceeded,
    MediaThreadPool,
    media_budget,
    wait_for_all,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _png():
    image = io.BytesIO()
    Image.new("RGB", (8, 8), "navy").save(image, format="PNG")
    return image.getvalue()


def test_request_budget_spans_threads_and_source_forms(tmp_path):
    data = _png()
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


@pytest.mark.parametrize("encoding", ["plain", "unpadded", "lf", "crlf", "split pad"])
@pytest.mark.parametrize("size", [1000, 1001, 1002])
def test_inline_base64_is_charged_its_decoded_size(encoding, size):
    """A payload is charged what it decodes to, whatever its whitespace or padding,
    so it fits a budget of exactly that size."""
    data = bytes(range(256)) * 3 + bytes(size - 768)
    plain = base64.b64encode(data).decode()
    encoded = {
        "plain": plain,
        "unpadded": plain.rstrip("="),
        "lf": base64.encodebytes(data).decode(),
        "crlf": base64.encodebytes(data).decode().replace("\n", "\r\n"),
        "split pad": plain[:-1] + "\n" + plain[-1],
    }[encoding]
    url = "data:image/png;base64," + encoded
    with media_budget(size) as budget:
        assert media_io.get_image_bytes(url) == data
        assert budget.remaining == 0
    with media_budget(size - 1) as budget, pytest.raises(MediaBudgetExceeded):
        media_io.get_image_bytes(url)
    assert budget.remaining == size - 1
    # The first payload's estimate is given back, which leaves room for the second.
    with media_budget(2 * size) as budget:
        for _ in range(2):
            assert media_io.get_image_bytes(url) == data
        assert budget.remaining == 0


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
