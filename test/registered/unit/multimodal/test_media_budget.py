"""Check media accounting across source types and worker threads."""

import base64
import io
import sys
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
