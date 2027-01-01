import errno
import io
import logging
import shutil
import struct
import zlib

import numpy as np
import pytest
import torch
from PIL import Image

import sglang.multimodal_gen.runtime.entrypoints.utils as output_utils
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.utils import (
    MaterializedOutput,
    post_process_sample,
    save_materialized_output,
)
from sglang.multimodal_gen.runtime.postprocess import png_encoder, pyav_video_encoder
from sglang.multimodal_gen.runtime.postprocess.png_encoder import (
    encode_png_parallel,
    png_encoder_executor,
)
from sglang.multimodal_gen.runtime.postprocess.video import encoder as video_encoder
from sglang.multimodal_gen.runtime.postprocess.video import ffmpeg as x264


@pytest.mark.parametrize("pyav_available", [False, True])
@pytest.mark.parametrize("with_audio", [False, True])
def test_video_encoder_selection(tmp_path, monkeypatch, pyav_available, with_audio):
    calls = []

    class FakeWavFile:
        @staticmethod
        def write(*_args, **_kwargs):
            pass

    def pyav_save(*_args, **kwargs):
        calls.append(("pyav", kwargs))

    def ffmpeg_save(*_args, **kwargs):
        calls.append(("ffmpeg", kwargs))

    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: pyav_available)
    monkeypatch.setattr(pyav_video_encoder, "save_video_pyav", pyav_save)
    monkeypatch.setattr(x264, "save_video_ffmpeg", ffmpeg_save)
    monkeypatch.setattr(video_encoder, "scipy_wavfile", FakeWavFile)
    materialized = MaterializedOutput(
        sample=None,
        frames=[_rgb_frame()],
        audio=np.zeros((320, 2), dtype=np.float32) if with_audio else None,
        fps=24,
    )
    save_materialized_output(
        materialized,
        DataType.VIDEO,
        str(tmp_path / "clip.mp4"),
        audio_sample_rate=32000,
        x264_preset="ultrafast",
    )

    assert len(calls) == 1
    backend, kwargs = calls[0]
    assert backend == ("pyav" if pyav_available else "ffmpeg")
    assert kwargs["x264_preset"] == "ultrafast"
    if pyav_available:
        assert (kwargs["audio"] is not None) == with_audio
        assert kwargs["audio_sample_rate"] == (32000 if with_audio else None)
    else:
        assert ("audio_path" in kwargs) == with_audio


@pytest.mark.parametrize("diagnostics", [False, True])
def test_pyav_failure_falls_back_to_ffmpeg_and_redacts_paths(
    tmp_path, monkeypatch, caplog, diagnostics
):
    """PyAV fallback must warn with a safe category, gate path-bearing details
    behind SGLANG_DIFFUSION_CI_DIAGNOSTICS, and save via ffmpeg."""
    monkeypatch.setenv("SGLANG_DIFFUSION_CI_DIAGNOSTICS", "1" if diagnostics else "0")
    output_path = tmp_path / "private_tenant_dir" / "fallback.mp4"
    ffmpeg_calls = []

    def fail_with_path(path, *_args, **_kwargs):
        raise PermissionError(
            errno.EACCES,
            "Permission denied",
            f"{path}.pyav.tmp.mp4",
            None,
            path,
        )

    def ffmpeg_save(path, *_args, **kwargs):
        with open(path, "wb") as f:
            f.write(b"ffmpeg-output")
        ffmpeg_calls.append(kwargs)

    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: True)
    monkeypatch.setattr(pyav_video_encoder, "save_video_pyav", fail_with_path)
    monkeypatch.setattr(x264, "save_video_ffmpeg", ffmpeg_save)
    materialized = MaterializedOutput(sample=None, frames=[_rgb_frame()], fps=24)

    with caplog.at_level(logging.WARNING, logger=output_utils.logger.name):
        save_materialized_output(
            materialized,
            DataType.VIDEO,
            str(output_path),
            x264_preset="ultrafast",
        )

    assert len(ffmpeg_calls) == 1
    assert output_path.read_bytes() == b"ffmpeg-output"
    assert "falling back to ffmpeg" in caplog.text
    assert "PermissionError, errno=EACCES" in caplog.text
    assert ("private_tenant_dir" in caplog.text) is diagnostics


def test_pyav_failed_overwrite_preserves_existing_file(tmp_path):
    """A failed replacement save must not delete a pre-existing MP4."""
    output_path = tmp_path / "existing.mp4"
    original = b"existing-mp4-bytes"
    output_path.write_bytes(original)
    materialized = MaterializedOutput(sample=None, frames=[_rgb_frame()], fps=24)

    with pytest.raises(ValueError, match="video quality must be between 1 and 10"):
        save_materialized_output(
            materialized,
            DataType.VIDEO,
            str(output_path),
            output_compression=0,
            x264_preset="ultrafast",
        )

    assert output_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [output_path]


def _rgb_frame() -> np.ndarray:
    return np.array(
        [
            [[0, 32, 255], [64, 128, 192], [255, 224, 16]],
            [[9, 17, 33], [127, 128, 129], [240, 12, 88]],
        ],
        dtype=np.uint8,
    )


@pytest.mark.parametrize("output_compression", [None, 0, 75])
def test_png_output_saving_preserves_pixels(tmp_path, output_compression):
    frame = _rgb_frame()
    output_path = tmp_path / f"sample_{output_compression}.png"

    frames = post_process_sample(
        frame,
        DataType.IMAGE,
        fps=1,
        save_file_path=str(output_path),
        output_compression=output_compression,
    )

    assert output_path.exists()
    np.testing.assert_array_equal(frames[0], frame)
    np.testing.assert_array_equal(np.array(Image.open(output_path)), frame)


# compress_level 0 writes stored blocks itself; a small compressed PNG goes through Pillow
@pytest.mark.parametrize(
    ("output_compression", "expected_pillow_saves"),
    [(None, []), (0, []), (75, []), (100, [("PNG", 9)])],
)
def test_png_output_saving_skips_pillow_row_filters_when_uncompressed(
    tmp_path, monkeypatch, output_compression, expected_pillow_saves
):
    frame = _rgb_frame()
    output_path = tmp_path / f"sample_{output_compression}.png"

    def fail_imageio_imwrite(*args, **kwargs):
        raise AssertionError("PNG output should not go through imageio")

    original_save = Image.Image.save
    save_calls = []

    def save_spy(self, fp, format=None, **params):
        save_calls.append((format, params.get("compress_level")))
        return original_save(self, fp, format=format, **params)

    monkeypatch.setattr(output_utils.imageio, "imwrite", fail_imageio_imwrite)
    monkeypatch.setattr(Image.Image, "save", save_spy)

    post_process_sample(
        frame,
        DataType.IMAGE,
        fps=1,
        save_file_path=str(output_path),
        output_compression=output_compression,
    )

    assert save_calls == expected_pillow_saves
    np.testing.assert_array_equal(np.array(Image.open(output_path)), frame)


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, offset = [], 8
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        tag = data[offset + 4 : offset + 8]
        body = data[offset + 8 : offset + 8 + length]
        (crc,) = struct.unpack(">I", data[offset + 8 + length : offset + 12 + length])
        assert crc == zlib.crc32(tag + body), f"bad CRC in {tag!r}"
        chunks.append((tag, body))
        offset += 12 + length
    return chunks


@pytest.mark.parametrize("shape", [(37, 29), (37, 29, 3), (37, 29, 4), (1, 5, 3)])
@pytest.mark.parametrize("num_strips", [1, 2, 7, 64])
@pytest.mark.parametrize("compress_level", [0, 1, 9])
def test_parallel_png_strips_form_one_valid_stream(shape, num_strips, compress_level):
    """Strips deflated separately must join into one zlib stream with a correct
    header, combined Adler-32 and per-chunk CRCs, and decode to the same pixels."""
    frame = np.random.default_rng(0).integers(0, 256, size=shape, dtype=np.uint8)

    data = encode_png_parallel(
        frame,
        compress_level=compress_level,
        num_strips=num_strips,
        executor=png_encoder_executor(),
    )

    chunks = _png_chunks(data)
    idat = b"".join(body for tag, body in chunks if tag == b"IDAT")
    # zlib.decompress verifies the stream header and the trailing Adler-32.
    assert len(zlib.decompress(idat)) == shape[0] * (frame[0].size + 1)
    with Image.open(io.BytesIO(data)) as image:
        np.testing.assert_array_equal(np.asarray(image), frame)


@pytest.mark.parametrize("disabled", [False, True])
def test_large_compressed_png_frames_take_the_parallel_encoder_unless_disabled(
    tmp_path, monkeypatch, disabled
):
    frame = np.random.default_rng(1).integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    output_path = tmp_path / "large.png"
    original_save = Image.Image.save
    pillow_saves = []

    def save_spy(self, fp, format=None, **params):
        pillow_saves.append((format, params.get("compress_level")))
        return original_save(self, fp, format=format, **params)

    monkeypatch.setattr(png_encoder, "PARALLEL_PNG_MIN_BYTES", frame.nbytes)
    monkeypatch.setattr(Image.Image, "save", save_spy)
    if disabled:
        monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG", "1")
    else:
        monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG", raising=False)

    save_materialized_output(
        MaterializedOutput(sample=None, frames=[frame]),
        DataType.IMAGE,
        str(output_path),
        output_compression=11,  # compress_level 1; the default writes stored blocks
    )

    assert pillow_saves == ([("PNG", 1)] if disabled else [])
    with Image.open(output_path) as image:
        np.testing.assert_array_equal(np.asarray(image), frame)


@pytest.mark.parametrize("extension", ["jpg", "jpeg", "JPG"])
@pytest.mark.parametrize("alpha", [0, 128, 255])
def test_rgba_jpeg_output_composites_on_white(tmp_path, extension, alpha):
    """Composite RGBA onto a white background before JPEG encoding."""
    frame = np.full((32, 32, 4), [20, 80, 160, alpha], dtype=np.uint8)
    original = frame.copy()
    output_path = tmp_path / f"rgba.{extension}"

    save_materialized_output(
        MaterializedOutput(sample=None, frames=[frame]),
        DataType.IMAGE,
        str(output_path),
        output_compression=75,
    )

    with Image.open(output_path) as image:
        assert image.format == "JPEG" and image.mode == "RGB"
        assert image.size == (32, 32)
        actual = np.asarray(image).copy()
    expected = (np.array([20, 80, 160]) * alpha + 255 * (255 - alpha) + 127) // 255
    # JPEG is lossy; a constant-color image should stay within a few levels.
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=3)
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("extension", ["jpg", "webp"])
def test_16_bit_frame_in_a_non_png_format_is_rejected(tmp_path, extension):
    frame = np.full((4, 4), 40000, dtype=np.uint16)
    output_path = tmp_path / f"gray16.{extension}"

    with pytest.raises(ValueError, match='output_format="png"'):
        save_materialized_output(
            MaterializedOutput(sample=None, frames=[frame]),
            DataType.IMAGE,
            str(output_path),
        )
    assert not output_path.exists()


def test_rgba_png_output_preserves_transparent_pixels(tmp_path):
    rgb = _rgb_frame()
    alpha = np.array([[0, 64, 128], [192, 254, 255]], dtype=np.uint8)
    frame = np.concatenate([rgb, alpha[..., None]], axis=-1)
    output_path = tmp_path / "rgba.png"

    save_materialized_output(
        MaterializedOutput(sample=None, frames=[frame]),
        DataType.IMAGE,
        str(output_path),
        output_compression=75,
    )

    with Image.open(output_path) as image:
        assert image.mode == "RGBA"
        np.testing.assert_array_equal(np.asarray(image), frame)


@pytest.mark.parametrize("output_compression", [None, 100])
def test_integer_tensor_sample_is_saved_at_its_own_bit_depth(
    tmp_path, output_compression
):
    # 0x1234 tells a big-endian sample from a byte-swapped one
    pixels = torch.tensor([[0, 255, 256], [0x1234, 32767, 65535]], dtype=torch.uint16)
    output_path = tmp_path / "gray16.png"

    post_process_sample(
        pixels.reshape(1, 1, 2, 3),
        DataType.IMAGE,
        fps=1,
        save_file_path=str(output_path),
        output_compression=output_compression,
    )

    with Image.open(output_path) as image:
        assert image.mode == "I;16"
        np.testing.assert_array_equal(np.asarray(image), pixels.numpy())


def test_16_bit_rgb_png_keeps_every_sample(tmp_path):
    frame = np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3) * 3641
    data = png_encoder.encode_png(frame, None)

    chunks = dict(_png_chunks(data))
    width, height, bit_depth, color_type = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (width, height, bit_depth, color_type) == (3, 2, 16, 2)
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(2, -1)
    np.testing.assert_array_equal(
        rows[:, 1:].copy().view(">u2").reshape(2, 3, 3), frame
    )


def test_single_channel_float_sample_is_saved_as_8_bit_grayscale(tmp_path):
    sample = torch.tensor([[0.0, 0.5], [0.999, 1.0]]).reshape(1, 1, 2, 2)
    output_path = tmp_path / "gray8.png"

    post_process_sample(sample, DataType.IMAGE, fps=1, save_file_path=str(output_path))

    with Image.open(output_path) as image:
        assert image.mode == "L"
        np.testing.assert_array_equal(
            np.asarray(image), np.array([[0, 127], [254, 255]], np.uint8)
        )


def test_warm_image_writer_takes_the_default_jpeg_path(tmp_path, monkeypatch):
    written = []
    imwrite = output_utils.imageio.imwrite

    def imwrite_spy(uri, frame, **kwargs):
        written.append((uri, kwargs))
        return imwrite(uri, frame, **kwargs)

    monkeypatch.setattr(output_utils.imageio, "imwrite", imwrite_spy)
    monkeypatch.chdir(tmp_path)

    output_utils.warm_image_writer()

    assert written == [("<bytes>", {"format": ".jpg", "quality": 75})]
    assert list(tmp_path.iterdir()) == []


def test_video_with_audio_uses_single_pass_encoder(tmp_path, monkeypatch):
    output_path = tmp_path / "sample.mp4"
    calls = []

    class FakeWavFile:
        @staticmethod
        def write(*_args, **_kwargs):
            pass

    def encode_spy(path, frames, **kwargs):
        calls.append((path, frames, kwargs))
        assert kwargs["audio_path"].endswith(".wav")
        assert kwargs["quality"] == 5

    def fail_legacy_mux(**_kwargs):
        raise AssertionError("the two-pass mux path should not run")

    monkeypatch.setattr(x264, "save_video_ffmpeg", encode_spy)
    monkeypatch.setattr(video_encoder, "scipy_wavfile", FakeWavFile)
    monkeypatch.setattr(video_encoder, "_maybe_mux_audio_into_mp4", fail_legacy_mux)

    materialized = MaterializedOutput(
        sample=None,
        frames=[_rgb_frame()],
        audio=np.zeros((320, 2), dtype=np.float32),
        fps=24,
    )
    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: False)
    save_materialized_output(
        materialized,
        DataType.VIDEO,
        str(output_path),
        audio_sample_rate=32000,
    )

    assert len(calls) == 1


def test_x264_preset_reaches_every_video_save_path(tmp_path, monkeypatch):
    presets = []

    class FakeWavFile:
        @staticmethod
        def write(*_args, **_kwargs):
            pass

    def parallel_save(samples, _paths, **kwargs):
        presets.append(("parallel", kwargs["x264_preset"]))
        return [False] * len(samples)

    def direct_save(**kwargs):
        presets.append(("direct", kwargs["x264_preset"]))
        return False

    def pyav_spy(_path, _frames, **kwargs):
        presets.append(("pyav", kwargs["x264_preset"]))

    def encode_spy(_path, _frames, **kwargs):
        encoder = "single-pass" if "audio_path" in kwargs else "ffmpeg"
        presets.append((encoder, kwargs["x264_preset"]))

    monkeypatch.setattr(video_encoder, "_try_save_cuda_videos_direct", parallel_save)
    monkeypatch.setattr(video_encoder, "_try_save_cuda_video_direct", direct_save)
    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: True)
    monkeypatch.setattr(pyav_video_encoder, "save_video_pyav", pyav_spy)
    monkeypatch.setattr(x264, "save_video_ffmpeg", encode_spy)
    monkeypatch.setattr(video_encoder, "scipy_wavfile", FakeWavFile)

    output_utils.save_outputs(
        [torch.zeros((3, 1, 2, 3)), torch.zeros((3, 1, 2, 3))],
        DataType.VIDEO,
        fps=24,
        save_output=True,
        build_output_path=lambda idx: str(tmp_path / f"pyav_{idx}.mp4"),
        x264_preset="ultrafast",
    )
    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: False)
    output_utils.save_outputs(
        [torch.zeros((3, 1, 2, 3)), torch.zeros((3, 1, 2, 3))],
        DataType.VIDEO,
        fps=24,
        save_output=True,
        build_output_path=lambda idx: str(tmp_path / f"sample_{idx}.mp4"),
        x264_preset="ultrafast",
    )
    save_materialized_output(
        MaterializedOutput(
            sample=None,
            frames=[_rgb_frame()],
            audio=np.zeros((320, 2), dtype=np.float32),
            fps=24,
        ),
        DataType.VIDEO,
        str(tmp_path / "with_audio.mp4"),
        audio_sample_rate=32000,
        x264_preset="ultrafast",
    )

    assert {encoder for encoder, _ in presets} == {
        "parallel",
        "direct",
        "pyav",
        "ffmpeg",
        "single-pass",
    }
    assert {preset for _, preset in presets} == {"ultrafast"}


def test_video_audio_single_pass_failure_falls_back(tmp_path, monkeypatch):
    output_path = tmp_path / "sample.mp4"
    calls = []
    mux_calls = []

    class FakeWavFile:
        @staticmethod
        def write(*_args, **_kwargs):
            pass

    def encode_spy(path, frames, **kwargs):
        calls.append((path, frames, kwargs))
        if "audio_path" in kwargs:
            raise RuntimeError("unsupported audio input")

    monkeypatch.setattr(x264, "save_video_ffmpeg", encode_spy)
    monkeypatch.setattr(video_encoder, "scipy_wavfile", FakeWavFile)
    monkeypatch.setattr(
        video_encoder,
        "_maybe_mux_audio_into_mp4",
        lambda **kwargs: mux_calls.append(kwargs),
    )

    materialized = MaterializedOutput(
        sample=None,
        frames=[_rgb_frame()],
        audio=np.zeros((320, 2), dtype=np.float32),
        fps=24,
    )
    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: False)
    save_materialized_output(
        materialized,
        DataType.VIDEO,
        str(output_path),
        audio_sample_rate=32000,
    )

    assert len(calls) == 2
    assert "audio_path" in calls[0][2]
    assert "audio_path" not in calls[1][2]
    assert len(mux_calls) == 1


@pytest.mark.parametrize(
    ("height", "available_cpus", "expected_threads"),
    [
        (768, 256, 24),
        (720, 256, 22),
        (2160, 16, 24),
        (4320, 256, 128),
        (16, 1, 1),
    ],
)
def test_x264_auto_thread_count(monkeypatch, height, available_cpus, expected_threads):
    monkeypatch.setattr(
        output_utils.os,
        "sched_getaffinity",
        lambda _pid: set(range(available_cpus)),
    )

    assert x264.x264_auto_thread_count(height) == expected_threads


def test_video_direct_save_short_circuits_materialization(tmp_path, monkeypatch):
    output_path = tmp_path / "sample.mp4"
    direct_calls = []

    monkeypatch.setattr(
        video_encoder,
        "_try_save_cuda_video_direct",
        lambda **kwargs: direct_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(
        output_utils,
        "post_process_sample",
        lambda *_args, **_kwargs: pytest.fail(
            "successful direct save should skip frame materialization"
        ),
    )

    paths = output_utils.save_outputs(
        [torch.zeros((3, 1, 2, 3))],
        DataType.VIDEO,
        fps=24,
        save_output=True,
        build_output_path=lambda _idx: str(output_path),
    )

    assert paths == [str(output_path)]
    assert len(direct_calls) == 1


def test_nvenc_saves_cpu_tensor_with_audio(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
        supports_nvenc,
    )

    if not torch.cuda.is_available() or not supports_nvenc(
        torch.device("cuda", torch.cuda.current_device())
    ):
        pytest.skip("requires H.264 NVENC")
    if video_encoder.scipy_wavfile is None:
        pytest.skip("requires scipy to mux audio")
    av = pytest.importorskip("av")

    output_path = tmp_path / "cpu_video_audio.mp4"
    frames = torch.full((3, 4, 256, 256), 0.5)
    audio = np.zeros(3200, dtype=np.float32)

    monkeypatch.setattr(
        x264,
        "save_video_ffmpeg",
        lambda *_args, **_kwargs: pytest.fail("NVENC output fell back to CPU"),
    )
    monkeypatch.setattr(
        pyav_video_encoder,
        "save_video_pyav",
        lambda *_args, **_kwargs: pytest.fail("NVENC output fell back to CPU"),
    )
    monkeypatch.setenv("SGLANG_USE_NVENC", "1")
    paths = output_utils.save_outputs(
        [frames],
        DataType.VIDEO,
        fps=24,
        save_output=True,
        build_output_path=lambda _idx: str(output_path),
        audio=audio,
        audio_sample_rate=16000,
    )

    assert paths == [str(output_path)]
    with av.open(str(output_path)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 4
        assert len(container.streams.audio) == 1


def test_nvenc_unavailable_preserves_cuda_audio_encoder(tmp_path, monkeypatch):
    from unittest import mock

    from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
        NvencVideoEncoder,
    )

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    frames = torch.zeros((3, 2, 8, 8), device="cuda")
    audio = np.zeros(800, dtype=np.float32)
    writer = mock.Mock()
    open_cpu = mock.Mock(return_value=writer)
    monkeypatch.setattr(NvencVideoEncoder, "open", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(video_encoder.CudaVideoEncoder, "open", open_cpu)
    monkeypatch.setenv("SGLANG_USE_NVENC", "1")
    saved = video_encoder._try_save_cuda_video_direct(
        save_file_path=str(tmp_path / "fallback.mp4"),
        sample=(frames, audio),
        fps=24,
        audio_sample_rate=16000,
        output_compression=None,
    )

    assert saved
    assert open_cpu.call_args.kwargs["audio"] is audio
    assert writer.write.call_args.args[0] is frames
    writer.close.assert_called_once()


def test_multiple_videos_use_parallel_direct_save_with_serial_fallback(
    tmp_path, monkeypatch
):
    outputs = [torch.zeros((3, 1, 2, 3)), torch.ones((3, 1, 2, 3))]
    direct_calls = []

    def parallel_save(samples, paths, **kwargs):
        direct_calls.append((samples, paths, kwargs))
        return [True, False]

    serial_calls = []

    monkeypatch.setattr(video_encoder, "_try_save_cuda_videos_direct", parallel_save)
    monkeypatch.setattr(
        video_encoder,
        "_try_save_cuda_video_direct",
        lambda **kwargs: serial_calls.append(kwargs) or True,
    )
    monkeypatch.setattr(
        output_utils,
        "post_process_sample",
        lambda *_args, **_kwargs: pytest.fail(
            "successful parallel direct saves should skip frame materialization"
        ),
    )

    paths = output_utils.save_outputs(
        outputs,
        DataType.VIDEO,
        fps=24,
        save_output=True,
        build_output_path=lambda idx: str(tmp_path / f"sample_{idx}.mp4"),
    )

    assert paths == [str(tmp_path / "sample_0.mp4"), str(tmp_path / "sample_1.mp4")]
    assert len(direct_calls) == 1
    samples, save_paths, kwargs = direct_calls[0]
    assert all(actual is expected for actual, expected in zip(samples, outputs))
    assert save_paths == paths
    assert kwargs["fps"] == 24
    assert len(serial_calls) == 1
    assert serial_calls[0]["save_file_path"] == paths[1]


def test_video_output_preserves_pinned_encoder(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "/system/ffmpeg")
    monkeypatch.setattr(x264.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "/pinned/ffmpeg")
    assert x264.resolve_ffmpeg_exe() == "/pinned/ffmpeg"


def test_stored_png_reuses_only_block_layout(monkeypatch):
    monkeypatch.setattr(png_encoder, "_stored_layout", (0, ()))
    monkeypatch.setattr(png_encoder, "_thread_count", lambda: 4)
    monkeypatch.setattr(
        png_encoder.envs, "SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG", False
    )
    rng = np.random.default_rng(43)
    layout = None
    for _ in range(2):
        frame = rng.integers(0, 256, size=(2048, 3072, 3), dtype=np.uint8)[:, ::-1]
        data = png_encoder.encode_png(frame, None)
        rows = np.zeros((2048, 1 + 3072 * 3), np.uint8)
        rows[:, 1:] = frame.reshape(2048, -1)
        payload = b"".join(body for tag, body in _png_chunks(data) if tag == b"IDAT")
        assert payload == zlib.compress(rows, 0)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(data))), frame)
        if layout is None:
            layout = png_encoder._stored_layout
            assert layout[0] == rows.nbytes and layout[1]
        else:
            assert png_encoder._stored_layout is layout


def test_large_16_bit_stored_png_matches_on_the_parallel_path(monkeypatch):
    monkeypatch.setattr(png_encoder, "_stored_layout", (0, ()))
    monkeypatch.setattr(png_encoder, "_thread_count", lambda: 4)
    monkeypatch.setattr(
        png_encoder.envs, "SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG", False
    )
    rng = np.random.default_rng(44)
    for _ in range(2):  # the first encode learns the block layout, the second reuses it
        frame = rng.integers(0, 65536, size=(2048, 4096), dtype=np.uint16)
        data = png_encoder.encode_png(frame, None)
        rows = np.zeros((2048, 1 + 4096 * 2), np.uint8)
        rows[:, 1:] = frame.astype(">u2").view(np.uint8)
        payload = b"".join(body for tag, body in _png_chunks(data) if tag == b"IDAT")
        assert payload == zlib.compress(rows, 0)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(data))), frame)
    assert png_encoder._stored_layout[0] == rows.nbytes


def test_stored_png_rejects_incompatible_layout():
    payload = zlib.compress(bytes(4096), 0)
    assert not png_encoder._stored_blocks(payload, 4095)
    assert not png_encoder._stored_blocks(payload[:-1], 4096)
    assert not png_encoder._stored_blocks(zlib.compress(bytes(4096)), 4096)
