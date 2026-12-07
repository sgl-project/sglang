"""Check encoded-media accounting across source types and worker threads."""

import base64
import io

import pytest
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import (
    MediaBudgetExceeded,
    MediaThreadPool,
    media_budget,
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


def test_wrapped_base64_is_charged_once():
    data = _png()
    wrapped = base64.encodebytes(data).decode()
    # One charge on the raw string (about 1.05x) fits; a second charge would not.
    with media_budget(int(1.5 * len(data))):
        assert media_io.get_image_bytes("data:image/png;base64," + wrapped) == data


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
