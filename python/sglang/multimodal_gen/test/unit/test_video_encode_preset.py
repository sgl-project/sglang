# SPDX-License-Identifier: Apache-2.0
"""The configured x264 preset has to reach the encoder, not just the command.

libx264 records the options it resolved into the mp4 it writes, so a real encode
can be checked against a reference encode made with the preset spelled out. That
catches the failure this guards against -- the preset never being passed, and
ffmpeg silently applying its own default.
"""

import errno
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pytest
import torch

import sglang.multimodal_gen.runtime.entrypoints.utils as output_utils
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.utils import (
    MaterializedOutput,
    save_materialized_output,
    save_outputs,
)
from sglang.multimodal_gen.runtime.postprocess import pyav_video_encoder
from sglang.multimodal_gen.runtime.postprocess.pyav_video_encoder import save_video_pyav
from sglang.multimodal_gen.runtime.postprocess.video import ffmpeg as x264

FPS = 8
FRAMES = 8
SIZE = 64
# Options libx264 derives from the preset alone, so a reference encode pins them
# without hard-coding values that move with the x264 build.
PRESET_DERIVED_KEYS = ("subme", "ref", "rc_lookahead", "me", "trellis")


@pytest.mark.skipif(os.name != "posix", reason="fixture uses an executable script")
def test_local_codec_children_receive_only_execution_settings(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        material_io,
    )

    for key in ("SGLANG_S3_SECRET_ACCESS_KEY", "APP_PRIVATE_FIXTURE"):
        monkeypatch.setenv(key, "synthetic")
    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    # Observe the actual child's environment, not a dict built by the parent.
    script = (
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert 'SGLANG_S3_SECRET_ACCESS_KEY' not in os.environ\n"
        "assert 'APP_PRIVATE_FIXTURE' not in os.environ\n"
        "assert os.environ['OMP_THREAD_LIMIT'] == '2'\n"
        "if os.path.basename(sys.argv[0]) == 'ffprobe': print('{\"streams\": []}')\n"
        "else: assert sys.stdin.buffer.read()\n"
    )
    for name in ("ffmpeg", "ffprobe"):
        tool = tmp_path / name
        tool.write_text(script)
        tool.chmod(0o700)
    monkeypatch.setattr(x264, "resolve_ffmpeg_exe", lambda: "ffmpeg")
    x264.save_video_ffmpeg(
        str(tmp_path / "fixture.mp4"),
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        fps=FPS,
        quality=5,
    )
    monkeypatch.setattr(material_io, "_ffprobe_entries", None)
    assert material_io._ffprobe_media("fixture") == {"streams": []}
    assert os.environ["APP_PRIVATE_FIXTURE"] == "synthetic"


def _x264_options(path) -> dict[str, str]:
    """The `options:` line libx264 embeds in its own output."""
    blob = path.read_bytes()
    start = blob.find(b"x264 - core")
    assert start >= 0, "libx264 did not stamp its settings into the file"
    text = blob[start : blob.find(b"\x00", start)].decode("utf-8", "replace")
    _, _, options = text.partition("options: ")
    return dict(kv.split("=", 1) for kv in options.split() if "=" in kv)


def _reference_encode(tmp_path, frames, preset):
    out = tmp_path / f"ref_{preset}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE}x{SIZE}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-vcodec",
            "libx264",
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        input=frames.tobytes(),
        check=True,
    )
    return out


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_saved_video_carries_the_configured_preset(tmp_path):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
    sample = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0

    saved = tmp_path / "clip.mp4"
    paths = save_outputs([sample], DataType.VIDEO, FPS, True, lambda _idx: str(saved))

    assert paths == [str(saved)] and saved.exists()
    got = _x264_options(saved)
    expected = _x264_options(_reference_encode(tmp_path, frames, x264.X264_PRESET))
    for key in PRESET_DERIVED_KEYS:
        assert got.get(key) == expected.get(key), (
            f"{key} does not match {x264.X264_PRESET}"
        )

    if x264.X264_PRESET != "medium":
        # ffmpeg's implicit default, i.e. what a dropped -preset would give.
        default = _x264_options(_reference_encode(tmp_path, frames, "medium"))
        assert any(got.get(k) != default.get(k) for k in PRESET_DERIVED_KEYS), (
            "encode is indistinguishable from ffmpeg's default preset"
        )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize(
    "device",
    [
        # host and CUDA tensors use the same system ffmpeg encoder
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="direct save needs CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("preset", ["ultrafast", "slow"])
def test_request_preset_reaches_the_encoder(tmp_path, device, preset):
    rng = np.random.default_rng(2)
    frames = rng.integers(0, 256, (FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
    sample = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0

    saved = tmp_path / "clip.mp4"
    save_outputs(
        [sample.to(device)],
        DataType.VIDEO,
        FPS,
        True,
        lambda _idx: str(saved),
        x264_preset=preset,
    )

    got = _x264_options(saved)
    expected = _x264_options(_reference_encode(tmp_path, frames, preset))
    for key in PRESET_DERIVED_KEYS:
        assert got.get(key) == expected.get(key), f"{key} does not match {preset}"


def test_unknown_preset_is_rejected():
    assert SamplingParams(x264_preset="ultrafast").x264_preset == "ultrafast"
    assert SamplingParams().x264_preset is None
    with pytest.raises(ValueError, match="x264_preset must be one of"):
        SamplingParams(x264_preset="lightspeed")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_saved_video_decodes_to_every_frame(tmp_path):
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 256, (FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
    sample = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0

    saved = tmp_path / "clip.mp4"
    save_outputs([sample], DataType.VIDEO, FPS, True, lambda _idx: str(saved))

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames,codec_name",
            "-of",
            "csv=p=0",
            str(saved),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    codec, count = probe.split(",")
    assert codec == "h264"
    assert int(count) == FRAMES


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("with_audio", [False, True])
@pytest.mark.parametrize("compression", [0, 10, 100])
def test_materialized_video_uses_ffmpeg(tmp_path, monkeypatch, with_audio, compression):
    def reject_imageio(*args, **kwargs):
        raise AssertionError("video output must use ffmpeg directly")

    monkeypatch.setattr(output_utils.imageio, "mimsave", reject_imageio)
    rng = np.random.default_rng(3)
    # non-contiguous RGB and non-macroblock dimensions exercise the raw pipe and scaling
    frames = rng.integers(0, 256, (FRAMES, 30, 34, 3), dtype=np.uint8)[:, :, ::-1]
    saved = tmp_path / "materialized.mp4"
    monkeypatch.setattr(pyav_video_encoder, "is_pyav_available", lambda: False)
    save_materialized_output(
        MaterializedOutput(
            sample=None,
            frames=list(frames),
            audio=np.zeros((32000, 2), dtype=np.float32) if with_audio else None,
            fps=FPS,
        ),
        DataType.VIDEO,
        str(saved),
        audio_sample_rate=32000,
        output_compression=compression,
        x264_preset="ultrafast",
    )
    streams = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(saved),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (48, 32)
    assert video["codec_name"] == "h264"
    assert int(video["nb_read_frames"]) == FRAMES
    assert video["r_frame_rate"] == f"{FPS}/1"
    options = _x264_options(saved)
    if compression == 100:
        assert options["qp"] == "0"
    else:
        assert options["crf"] == f"{int((1 - compression / 100) * 51):.1f}"
    audio = [stream for stream in streams if stream["codec_type"] == "audio"]
    assert bool(audio) == with_audio
    if with_audio:
        assert audio[0]["codec_name"] == "aac"
        assert audio[0]["sample_rate"] == "32000"
        assert audio[0]["channels"] == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ffmpeg_failure_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="ffmpeg video encoding failed"):
        x264.save_video_ffmpeg(
            str(tmp_path / "invalid.mp4"),
            [np.zeros((16, 16, 3), dtype=np.uint8)],
            fps=FPS,
            quality=5,
            x264_preset="invalid",
        )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("compression", [10, 100])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("sample_rate", [None, 32000, 13000])
def test_materialized_video_uses_pyav(
    tmp_path, monkeypatch, compression, channels, sample_rate
):
    pytest.importorskip("av")
    with_audio = sample_rate is not None

    def reject_fallback(*args, **kwargs):
        raise AssertionError("video output must use PyAV directly")

    monkeypatch.setattr(output_utils.imageio, "mimsave", reject_fallback)
    monkeypatch.setattr(x264, "save_video_ffmpeg", reject_fallback)
    rng = np.random.default_rng(3)
    # Exercise non-contiguous RGB input and macroblock-aligned scaling.
    frames = rng.integers(0, 256, (FRAMES, 30, 34, channels), dtype=np.uint8)[
        :, :, ::-1
    ]
    saved = tmp_path / "materialized.mp4"
    save_materialized_output(
        MaterializedOutput(
            sample=None,
            frames=list(frames),
            audio=np.zeros((sample_rate, 2), dtype=np.float32) if with_audio else None,
            fps=FPS,
        ),
        DataType.VIDEO,
        str(saved),
        audio_sample_rate=sample_rate,
        output_compression=compression,
        x264_preset="ultrafast",
    )
    streams = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(saved),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (48, 32)
    assert video["codec_name"] == "h264"
    assert int(video["nb_read_frames"]) == FRAMES
    assert video["r_frame_rate"] == f"{FPS}/1"
    options = _x264_options(saved)
    if compression == 100:
        assert options["qp"] == "0"
    else:
        assert options["crf"] == f"{int((1 - compression / 100) * 51):.1f}"
    audio = [stream for stream in streams if stream["codec_type"] == "audio"]
    assert bool(audio) == with_audio
    if with_audio:
        assert audio[0]["codec_name"] == "aac"
        assert audio[0]["sample_rate"] == str(32000 if sample_rate == 32000 else 12000)
        assert audio[0]["channels"] == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("encode", [x264.save_video_ffmpeg, save_video_pyav])
def test_x264_preserves_1080p(tmp_path, encode):
    """Macroblock padding must not stretch a 1080p frame to 1088 visible rows."""
    av = pytest.importorskip("av")
    path = str(tmp_path / "1080p.mp4")
    encode(path, [np.zeros((1080, 1920, 3), dtype=np.uint8)], fps=25, quality=8)
    with av.open(path) as video:
        frame = next(video.decode(video=0))
        assert (frame.width, frame.height) == (1920, 1080)


def test_pyav_failure_is_reported(tmp_path):
    pytest.importorskip("av")
    with pytest.raises(RuntimeError, match="PyAV video encoding failed"):
        save_video_pyav(
            str(tmp_path / "invalid.mp4"),
            [np.zeros((16, 16, 3), dtype=np.uint8)],
            fps=FPS,
            quality=5,
            x264_preset="invalid",
        )
    assert list(tmp_path.iterdir()) == []


def _decode_clip(av, path):
    with av.open(str(path)) as container:
        frames = [
            frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
        ]
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return frames, None, None
        stream = container.streams.audio[0]
        audio = np.concatenate(
            [frame.to_ndarray() for frame in container.decode(audio=0)], axis=-1
        )
        return frames, stream.rate, audio


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize(
    ("sample_rate", "expected_rate", "max_shm_frames"),
    [(44100, 44100, None), (20000, 22050, 18)],
)
def test_pyav_preserves_frame_order_and_resampled_audio_parity(
    tmp_path, monkeypatch, sample_rate, expected_rate, max_shm_frames
):
    """Clips longer than the 16-frame conversion queue (and across shared-memory
    chunk boundaries) must decode in exact submission order matching ffmpeg, and
    non-AAC sample rates must resample without duration or pitch drift."""
    av = pytest.importorskip("av")

    num_frames = 24
    assert num_frames > pyav_video_encoder._MAX_PENDING_FRAMES
    frames = [
        np.full(
            (SIZE, SIZE, 3),
            [12 + 10 * idx, 242 - 10 * idx, 128],
            dtype=np.uint8,
        )
        for idx in range(num_frames)
    ]
    tone_hz = 440.0
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    sine = (0.5 * np.sin(2 * np.pi * tone_hz * t)).astype(np.float32)
    audio = np.stack([sine, sine], axis=1)
    materialized = MaterializedOutput(sample=None, frames=frames, audio=audio, fps=FPS)

    ffmpeg_saved = tmp_path / f"ffmpeg_{sample_rate}.mp4"
    with monkeypatch.context() as m:
        m.setattr(pyav_video_encoder, "is_pyav_available", lambda: False)
        save_materialized_output(
            materialized,
            DataType.VIDEO,
            str(ffmpeg_saved),
            audio_sample_rate=sample_rate,
            output_compression=80,
            x264_preset="ultrafast",
        )

    if max_shm_frames is not None:
        monkeypatch.setattr(
            pyav_video_encoder,
            "_MAX_SHM_FRAMES_BYTES",
            max_shm_frames * frames[0].nbytes,
        )
    monkeypatch.setattr(
        x264,
        "save_video_ffmpeg",
        lambda *_args, **_kwargs: pytest.fail("PyAV encode should not fall back"),
    )
    pyav_saved = tmp_path / f"pyav_{sample_rate}.mp4"
    save_materialized_output(
        materialized,
        DataType.VIDEO,
        str(pyav_saved),
        audio_sample_rate=sample_rate,
        output_compression=80,
        x264_preset="ultrafast",
    )

    pyav_rgb, pyav_rate, pyav_audio = _decode_clip(av, pyav_saved)
    ff_rgb, ff_rate, ff_audio = _decode_clip(av, ffmpeg_saved)

    assert len(pyav_rgb) == len(ff_rgb) == num_frames
    mean_r = [float(frame[:, :, 0].mean()) for frame in pyav_rgb]
    mean_g = [float(frame[:, :, 1].mean()) for frame in pyav_rgb]
    assert all(a < b for a, b in zip(mean_r, mean_r[1:]))
    assert all(a > b for a, b in zip(mean_g, mean_g[1:]))
    for idx, (pf, ff) in enumerate(zip(pyav_rgb, ff_rgb)):
        assert abs(float(pf[:, :, 0].mean()) - (12 + 10 * idx)) < 10.0
        assert abs(float(pf[:, :, 1].mean()) - (242 - 10 * idx)) < 10.0
        assert abs(float(pf.mean()) - float(ff.mean())) < 5.0

    assert pyav_audio is not None and ff_audio is not None
    assert pyav_rate == expected_rate
    assert pyav_audio.shape[0] == ff_audio.shape[0] == 2
    pyav_dur = pyav_audio.shape[-1] / pyav_rate
    ff_dur = ff_audio.shape[-1] / ff_rate
    assert 0.95 <= pyav_dur <= 1.10
    assert abs(pyav_dur - ff_dur) < 0.15
    pyav_rms = float(np.sqrt(np.mean(pyav_audio.astype(np.float64) ** 2)))
    ff_rms = float(np.sqrt(np.mean(ff_audio.astype(np.float64) ** 2)))
    assert pyav_rms > 0.25
    assert abs(pyav_rms - ff_rms) < 0.05
    # Verify AudioResampler preserved the 440 Hz tone rather than pitch-shifting.
    mono = pyav_audio[0].astype(np.float64)
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / pyav_rate)
    peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(mono))))])
    assert abs(peak_hz - tone_hz) < 15.0


@pytest.mark.parametrize("diagnostics", [False, True])
def test_pyav_audio_failure_saves_silent_video(
    tmp_path, monkeypatch, caplog, diagnostics
):
    """Non-finite audio must fall back to a silent PyAV video and redact
    exception details unless SGLANG_DIFFUSION_CI_DIAGNOSTICS is enabled."""
    av = pytest.importorskip("av")
    monkeypatch.setenv("SGLANG_DIFFUSION_CI_DIAGNOSTICS", "1" if diagnostics else "0")
    monkeypatch.setattr(
        x264,
        "save_video_ffmpeg",
        lambda *_args, **_kwargs: pytest.fail("audio retry should stay on PyAV"),
    )
    saved = tmp_path / "silent_retry.mp4"
    frames = [np.full((SIZE, SIZE, 3), 80, dtype=np.uint8) for _ in range(4)]
    bad_audio = np.full((8000, 2), np.nan, dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger=pyav_video_encoder.logger.name):
        save_materialized_output(
            MaterializedOutput(sample=None, frames=frames, audio=bad_audio, fps=FPS),
            DataType.VIDEO,
            str(saved),
            audio_sample_rate=16000,
            x264_preset="ultrafast",
        )

    assert "saving silent video" in caplog.text
    assert "ValueError" in caplog.text
    assert ("non-finite" in caplog.text) is diagnostics
    with av.open(str(saved)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 4
        assert len(container.streams.audio) == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("mode", ["fallocate_enospc", "frame_exceeds_cap"])
def test_pyav_low_shm_falls_back_to_ffmpeg(tmp_path, monkeypatch, caplog, mode):
    """Low /dev/shm (fallocate ENOSPC) or a single frame above the shm cap must
    clean up any segment before writing to it and fall back cleanly to ffmpeg."""
    pytest.importorskip("av")
    frames = [np.full((SIZE, SIZE, 3), 64, dtype=np.uint8) for _ in range(4)]
    saved = tmp_path / f"{mode}.mp4"
    created_names: list[str] = []
    fallocate_calls: list[tuple[int, int, int]] = []

    if mode == "fallocate_enospc":
        real_shm = shared_memory.SharedMemory

        def tracked_shm(*args, **kwargs):
            shm = real_shm(*args, **kwargs)
            created_names.append(shm.name)
            return shm

        def fail_fallocate(fd, offset, length):
            fallocate_calls.append((fd, offset, length))
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(pyav_video_encoder.sys, "platform", "linux")
        monkeypatch.setattr(
            pyav_video_encoder.shared_memory, "SharedMemory", tracked_shm
        )
        monkeypatch.setattr(os, "posix_fallocate", fail_fallocate, raising=False)
        monkeypatch.setattr(
            pyav_video_encoder,
            "_copy_frames_to_shm",
            lambda *_args, **_kwargs: pytest.fail(
                "shm mapping must not be touched after fallocate failure"
            ),
        )
    else:
        monkeypatch.setattr(
            pyav_video_encoder, "_MAX_SHM_FRAMES_BYTES", frames[0].nbytes - 1
        )
        monkeypatch.setattr(
            pyav_video_encoder.shared_memory,
            "SharedMemory",
            lambda *_args, **_kwargs: pytest.fail(
                "oversized single frame must not allocate shared memory"
            ),
        )

    with caplog.at_level(logging.WARNING, logger=output_utils.logger.name):
        save_materialized_output(
            MaterializedOutput(sample=None, frames=frames, fps=FPS),
            DataType.VIDEO,
            str(saved),
            x264_preset="ultrafast",
        )

    assert "OSError, errno=ENOSPC" in caplog.text
    assert "falling back to ffmpeg" in caplog.text
    assert saved.is_file() and _x264_options(saved)
    if mode == "fallocate_enospc":
        assert len(fallocate_calls) == 1
        assert fallocate_calls[0][1] == 0
        assert fallocate_calls[0][2] >= frames[0].nbytes * len(frames)
        assert len(created_names) == 1
        with pytest.raises(FileNotFoundError):
            real_shm(name=created_names[0], create=False)


@pytest.mark.skipif(
    os.name != "posix", reason="uses POSIX worker script and os.replace"
)
@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("failure_kind", ["os_replace_path", "worker_stderr"])
def test_pyav_fallback_warning_redacts_private_details(
    tmp_path, monkeypatch, caplog, diagnostics, failure_kind
):
    """Fallback warnings must hide path-bearing os.replace errors and worker
    stderr unless SGLANG_DIFFUSION_CI_DIAGNOSTICS is enabled."""
    pytest.importorskip("av")
    monkeypatch.setenv("SGLANG_DIFFUSION_CI_DIAGNOSTICS", "1" if diagnostics else "0")
    frames = [np.full((SIZE, SIZE, 3), 32, dtype=np.uint8) for _ in range(2)]
    ffmpeg_calls = []

    def fake_ffmpeg(path, *_args, **_kwargs):
        ffmpeg_calls.append(path)

    monkeypatch.setattr(x264, "save_video_ffmpeg", fake_ffmpeg)

    if failure_kind == "os_replace_path":
        secret_token = "private_tenant_dir"
        output_path = tmp_path / secret_token / "clip.mp4"
        # Replacing a non-empty directory fails os.replace with IsADirectoryError
        # whose message contains both the sibling temp path and output_path.
        output_path.mkdir(parents=True)
        (output_path / "keep").write_bytes(b"x")
        expected_summary = "IsADirectoryError, errno=EISDIR"
    else:
        secret_token = "private_stderr_path"
        output_path = tmp_path / "stderr_crash.mp4"
        wrapper = tmp_path / "failing_pyav_worker.py"
        wrapper.write_text(
            "import sys\n"
            "sys.stdin.readline()\n"
            f"sys.stderr.write('/var/data/{secret_token}/clip.mp4: fatal\\n')\n"
            "sys.stderr.flush()\n"
            "sys.exit(1)\n"
        )
        pyav_video_encoder._shutdown_worker()
        monkeypatch.setattr(pyav_video_encoder, "_WORKER_SCRIPT", str(wrapper))
        expected_summary = "worker eof, returncode=1"

    try:
        with caplog.at_level(logging.WARNING, logger=output_utils.logger.name):
            save_materialized_output(
                MaterializedOutput(sample=None, frames=frames, fps=FPS),
                DataType.VIDEO,
                str(output_path),
                x264_preset="ultrafast",
            )
    finally:
        if failure_kind == "worker_stderr":
            pyav_video_encoder._shutdown_worker()

    assert ffmpeg_calls == [str(output_path)]
    assert "falling back to ffmpeg" in caplog.text
    assert expected_summary in caplog.text
    assert (secret_token in caplog.text) is diagnostics


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_pyav_stamps_x264_preset_and_thread_cap(tmp_path, monkeypatch):
    """PyAV must pass x264_auto_thread_count and preset into libx264 options."""
    pytest.importorskip("av")
    monkeypatch.setattr(pyav_video_encoder, "x264_auto_thread_count", lambda _h: 2)
    frames = [np.zeros((256, 256, 3), dtype=np.uint8) for _ in range(2)]
    saved = tmp_path / "capped.mp4"
    save_video_pyav(
        str(saved),
        frames,
        fps=FPS,
        quality=5,
        x264_preset="fast",
    )

    got = _x264_options(saved)
    assert got.get("threads") == "2"
    ref_frames = np.zeros((FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
    expected = _x264_options(_reference_encode(tmp_path, ref_frames, "fast"))
    for key in PRESET_DERIVED_KEYS:
        assert got.get(key) == expected.get(key), f"{key} does not match fast"


@pytest.mark.skipif(os.name != "posix", reason="uses SIGKILL to simulate worker crash")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_pyav_subprocess_crash_falls_back_and_recovers(tmp_path, monkeypatch, caplog):
    """A mid-flight PyAV worker SIGKILL must clean up temp files, fall back to
    ffmpeg for the current clip, and transparently respawn a fresh worker next."""
    av = pytest.importorskip("av")
    frames = [np.full((SIZE, SIZE, 3), 40 * (i + 1), dtype=np.uint8) for i in range(4)]

    first = tmp_path / "first.mp4"
    save_materialized_output(
        MaterializedOutput(sample=None, frames=frames, fps=FPS),
        DataType.VIDEO,
        str(first),
        x264_preset="ultrafast",
    )
    assert pyav_video_encoder._worker is not None
    first_pid = pyav_video_encoder._worker.process.pid

    # Kill the worker right after `begin` has created the sibling temp MP4.
    real_request = pyav_video_encoder._PyAVWorker.request
    killed = False

    def kill_mid_flight(self, payload, *, timeout):
        nonlocal killed
        if not killed and payload.get("cmd") == "frames":
            killed = True
            os.kill(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=5)
        return real_request(self, payload, timeout=timeout)

    monkeypatch.setattr(pyav_video_encoder._PyAVWorker, "request", kill_mid_flight)
    second = tmp_path / "recovered.mp4"
    with caplog.at_level(logging.WARNING, logger=output_utils.logger.name):
        save_materialized_output(
            MaterializedOutput(sample=None, frames=frames, fps=FPS),
            DataType.VIDEO,
            str(second),
            x264_preset="ultrafast",
        )

    assert killed
    assert "falling back to ffmpeg" in caplog.text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["first.mp4", "recovered.mp4"]
    with av.open(str(second)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 4

    # Subsequent call must spawn a brand-new PyAV worker and succeed without ffmpeg.
    monkeypatch.setattr(
        x264,
        "save_video_ffmpeg",
        lambda *_args, **_kwargs: pytest.fail("recovered worker should not use ffmpeg"),
    )
    third = tmp_path / "respawned.mp4"
    save_materialized_output(
        MaterializedOutput(sample=None, frames=frames, fps=FPS),
        DataType.VIDEO,
        str(third),
        x264_preset="ultrafast",
    )
    assert pyav_video_encoder._worker is not None
    assert pyav_video_encoder._worker.process.pid != first_pid
    with av.open(str(third)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 4


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_pyav_missing_package_falls_back_to_ffmpeg(tmp_path, monkeypatch, caplog):
    """When av is not installed, default video saving routes cleanly to ffmpeg."""
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args, **kwargs: (
            None if name == "av" else real_find_spec(name, *args, **kwargs)
        ),
    )
    saved = tmp_path / "no_av.mp4"
    frames = [np.zeros((SIZE, SIZE, 3), dtype=np.uint8) for _ in range(4)]

    with pytest.raises(ImportError, match="requires the av package"):
        save_video_pyav(str(saved), frames, fps=FPS, quality=5)

    with caplog.at_level(logging.WARNING, logger=output_utils.logger.name):
        save_materialized_output(
            MaterializedOutput(sample=None, frames=frames, fps=FPS),
            DataType.VIDEO,
            str(saved),
            x264_preset="ultrafast",
        )

    assert not caplog.text
    assert saved.is_file() and _x264_options(saved)


@pytest.mark.skipif(os.name != "posix", reason="fixture uses an executable script")
def test_pyav_worker_sanitizes_env_and_isolates_parent_av_import(tmp_path, monkeypatch):
    """PyAV worker must not inherit parent secrets, and parent encoding must not import av."""
    pytest.importorskip("av")
    for key in ("SGLANG_S3_SECRET_ACCESS_KEY", "APP_PRIVATE_FIXTURE"):
        monkeypatch.setenv(key, "synthetic")
    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")

    real_worker = pyav_video_encoder._WORKER_SCRIPT
    marker = tmp_path / "env_checked"
    wrapper = tmp_path / "pyav_env_wrapper.py"
    wrapper.write_text(
        "import os, runpy\n"
        "assert 'SGLANG_S3_SECRET_ACCESS_KEY' not in os.environ\n"
        "assert 'APP_PRIVATE_FIXTURE' not in os.environ\n"
        "assert os.environ['OMP_THREAD_LIMIT'] == '2'\n"
        f"with open({str(marker)!r}, 'w') as f:\n"
        "    f.write('ok')\n"
        f"runpy.run_path({real_worker!r}, run_name='__main__')\n"
    )

    pyav_video_encoder._shutdown_worker()
    monkeypatch.setattr(pyav_video_encoder, "_WORKER_SCRIPT", str(wrapper))
    try:
        saved = tmp_path / "sanitized.mp4"
        save_video_pyav(
            str(saved),
            [np.zeros((SIZE, SIZE, 3), dtype=np.uint8) for _ in range(2)],
            fps=FPS,
            quality=5,
            x264_preset="ultrafast",
        )
        assert marker.read_text() == "ok"
        assert saved.is_file() and saved.stat().st_size > 0
    finally:
        pyav_video_encoder._shutdown_worker()

    # Verify in a clean parent process that save_video_pyav never imports av.
    isolated_out = tmp_path / "parent_no_av.mp4"
    python_root = str(Path(pyav_video_encoder.__file__).resolve().parents[4])
    probe_env = dict(os.environ)
    probe_env["PYTHONPATH"] = (
        python_root + os.pathsep + probe_env["PYTHONPATH"]
        if probe_env.get("PYTHONPATH")
        else python_root
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np\n"
                "from sglang.multimodal_gen.runtime.postprocess.pyav_video_encoder import save_video_pyav\n"
                f"save_video_pyav({str(isolated_out)!r}, [np.zeros((32, 32, 3), dtype=np.uint8)], fps=8, quality=5, x264_preset='ultrafast')\n"
                "assert 'av' not in sys.modules, 'parent process must not import av'\n"
            ),
        ],
        env=probe_env,
        check=True,
    )
    assert isolated_out.is_file() and isolated_out.stat().st_size > 0
