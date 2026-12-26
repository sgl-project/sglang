# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GPU YUV420p conversion and parallel-GOP CudaVideoEncoder."""

from __future__ import annotations

import os
import subprocess
import unittest
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.postprocess.video import encoder as video_encoder
from sglang.multimodal_gen.runtime.postprocess.video import ffmpeg as x264
from sglang.multimodal_gen.runtime.postprocess.video.yuv_triton import (
    rgb_to_yuv420p_uint8,
)
from sglang.test.test_utils import CustomTestCase


def _fp64_rgb_to_yuv420p(frames_cpu: torch.Tensor) -> np.ndarray:
    rgb = (
        np.clip(frames_cpu.numpy().astype(np.float64) * 255.0, 0.0, 255.0)
        .astype(np.uint8)
        .astype(np.float64)
    )
    _, t, h, w = rgb.shape
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = np.clip(
        0.2567882353 * r + 0.5041294118 * g + 0.0979058824 * b + 16.5, 16.0, 235.0
    ).astype(np.uint8)
    r2 = r.reshape(t, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    g2 = g.reshape(t, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    b2 = b.reshape(t, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    u = np.clip(
        -0.1482228995 * r2 - 0.2909927868 * g2 + 0.4392156863 * b2 + 128.5,
        16.0,
        240.0,
    ).astype(np.uint8)
    v = np.clip(
        0.4392156863 * r2 - 0.3677883144 * g2 - 0.0714273719 * b2 + 128.5,
        16.0,
        240.0,
    ).astype(np.uint8)
    return np.concatenate(
        [y.reshape(t, -1), u.reshape(t, -1), v.reshape(t, -1)], axis=1
    )


class TestCudaVideoEncoderParallelGop(CustomTestCase):
    def test_rgb_to_yuv420p_matches_fp64_oracle(self):
        gen = torch.Generator().manual_seed(123)
        frames = torch.rand((3, 5, 64, 96), dtype=torch.float32, generator=gen)
        oracle = _fp64_rgb_to_yuv420p(frames)

        cpu_out = rgb_to_yuv420p_uint8(frames).numpy()
        self.assertEqual(cpu_out.shape, oracle.shape)
        self.assertLessEqual(
            int(np.abs(cpu_out.astype(np.int16) - oracle.astype(np.int16)).max()), 1
        )
        self.assertGreater(float(np.mean(cpu_out == oracle)), 0.999)

        if torch.cuda.is_available():
            cuda_out = rgb_to_yuv420p_uint8(frames.cuda()).cpu().numpy()
            self.assertEqual(cuda_out.shape, oracle.shape)
            self.assertLessEqual(
                int(np.abs(cuda_out.astype(np.int16) - oracle.astype(np.int16)).max()),
                1,
            )
            self.assertGreater(float(np.mean(cuda_out == oracle)), 0.999)

        with self.assertRaises(ValueError):
            rgb_to_yuv420p_uint8(torch.zeros((3, 1, 63, 64)))

    def test_plan_parallel_gop_guards_and_schedule(self):
        with patch.object(x264, "available_cpu_count", return_value=64):
            self.assertIsNone(video_encoder._plan_parallel_gop(16, 720, 1280))
            self.assertIsNone(video_encoder._plan_parallel_gop(81, 722, 1280))
            self.assertIsNone(video_encoder._plan_parallel_gop(81, 720, 1282))
            plan = video_encoder._plan_parallel_gop(81, 720, 1280)
            self.assertIsNotNone(plan)
            counts, threads = plan
            self.assertEqual(sum(counts), 81)
            self.assertGreaterEqual(len(counts), 2)
            self.assertLessEqual(len(counts), 6)
            self.assertGreaterEqual(counts[0], counts[-1])
            self.assertGreaterEqual(min(counts), 8)
            self.assertGreaterEqual(threads, 2)
            self.assertLessEqual(threads, 8)

        with patch.object(x264, "available_cpu_count", return_value=8):
            self.assertIsNone(video_encoder._plan_parallel_gop(81, 720, 1280))

    def test_concat_mp4_segments_command(self):
        cmd_no_audio = x264.concat_mp4_segments_command("list.txt", "out.mp4")
        self.assertIn("concat", cmd_no_audio)
        self.assertIn("-an", cmd_no_audio)
        self.assertIn("copy", cmd_no_audio)

        cmd_audio = x264.concat_mp4_segments_command(
            "list.txt", "out.mp4", wav_path="audio.wav"
        )
        self.assertIn("audio.wav", cmd_audio)
        self.assertIn("aac", cmd_audio)
        self.assertIn("0:v:0", cmd_audio)
        self.assertIn("1:a:0", cmd_audio)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_video_encoder_parallel_gop_end_to_end_and_abort(self):
        import tempfile

        h, w, num_frames = 128, 128, 48
        t_idx = torch.linspace(0.0, 1.0, num_frames, device="cuda").view(
            1, num_frames, 1, 1
        )
        y_idx = torch.linspace(0.0, 1.0, h, device="cuda").view(1, 1, h, 1)
        x_idx = torch.linspace(0.0, 1.0, w, device="cuda").view(1, 1, 1, w)
        frames = torch.cat(
            [
                (0.5 * x_idx + 0.5 * t_idx).expand(1, num_frames, h, w),
                (0.5 * y_idx + 0.5 * (1.0 - t_idx)).expand(1, num_frames, h, w),
                (0.25 + 0.5 * x_idx * y_idx).expand(1, num_frames, h, w),
            ],
            dim=0,
        ).contiguous()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "out.mp4")
            with patch.object(x264, "available_cpu_count", return_value=32):
                enc = video_encoder.CudaVideoEncoder.open(
                    out_path,
                    device=frames.device,
                    height=h,
                    width=w,
                    fps=16,
                    num_frames=num_frames,
                    output_compression=50,
                    max_queued_frames=16,
                )
            self.assertIsNotNone(enc)
            self.assertIsNotNone(enc._parallel_sink)
            sink_tmpdir = enc._parallel_sink._tmpdir
            for start in range(0, num_frames, 4):
                enc.write(frames[:, start : start + 4])
            enc.close()

            self.assertTrue(os.path.exists(out_path))
            self.assertFalse(os.path.exists(sink_tmpdir))

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            dec = subprocess.check_output(
                [
                    ffmpeg_exe,
                    "-v",
                    "error",
                    "-i",
                    out_path,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ]
            )
            self.assertEqual(len(dec), num_frames * h * w * 3)
            ref_rgb = (
                (frames.permute(1, 2, 3, 0).cpu().numpy() * 255.0)
                .clip(0, 255)
                .astype(np.float64)
            )
            dec_rgb = (
                np.frombuffer(dec, dtype=np.uint8)
                .reshape(num_frames, h, w, 3)
                .astype(np.float64)
            )
            mse = float(np.mean((ref_rgb - dec_rgb) ** 2))
            psnr = float("inf") if mse == 0 else 10.0 * np.log10((255.0**2) / mse)
            self.assertGreater(psnr, 40.0)

            # Verify abort cleans up temp directory and output path cleanly.
            abort_path = os.path.join(tmpdir, "aborted.mp4")
            with patch.object(x264, "available_cpu_count", return_value=32):
                enc2 = video_encoder.CudaVideoEncoder.open(
                    abort_path,
                    device=frames.device,
                    height=h,
                    width=w,
                    fps=16,
                    num_frames=num_frames,
                    output_compression=50,
                    max_queued_frames=16,
                )
            self.assertIsNotNone(enc2)
            abort_tmpdir = enc2._parallel_sink._tmpdir
            enc2.write(frames[:, :8])
            enc2.abort()
            self.assertFalse(os.path.exists(abort_tmpdir))
            self.assertFalse(os.path.exists(abort_path))


if __name__ == "__main__":
    unittest.main(verbosity=3)


def _ffprobe_streams(path: str) -> list[dict]:
    import json
    import shutil

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe not available")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", path],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)["streams"]


def _count_decoded_video_frames(path: str) -> int:
    proc = subprocess.run(
        [x264.resolve_ffmpeg_exe(), "-i", path, "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    decoded = None
    for line in proc.stderr.splitlines():
        if "frame=" in line:
            decoded = int(line.split("frame=")[1].strip().split()[0])
    assert decoded is not None
    return decoded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rgb_to_yuv420p_matches_ffmpeg_swscale_zero_bias() -> None:
    torch.manual_seed(123)
    h, w = 240, 320
    y_g = torch.linspace(0.0, 1.0, h, device="cuda").view(1, 1, h, 1)
    x_g = torch.linspace(0.0, 1.0, w, device="cuda").view(1, 1, 1, w)
    r = (0.5 + 0.45 * torch.sin(5.0 * x_g) * torch.cos(4.0 * y_g)).clamp(0.0, 1.0)
    g = (0.5 + 0.45 * torch.cos(3.0 * x_g) * torch.sin(6.0 * y_g)).clamp(0.0, 1.0)
    b = (0.5 + 0.45 * torch.sin(7.0 * (x_g + y_g))).clamp(0.0, 1.0)
    frames = torch.cat([r, g, b], dim=0).contiguous()  # [3, 1, H, W]

    yuv_gpu = rgb_to_yuv420p_uint8(frames)
    yuv_cpu = rgb_to_yuv420p_uint8(frames.cpu())
    assert torch.equal(yuv_gpu.cpu(), yuv_cpu)

    rgb_u8 = (
        (frames * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()
    )
    proc = subprocess.run(
        [
            x264.resolve_ffmpeg_exe(),
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ],
        input=rgb_u8.cpu().numpy().tobytes(),
        capture_output=True,
        check=True,
    )
    yuv_sw = np.frombuffer(proc.stdout, dtype=np.uint8)
    yuv_tr = yuv_gpu[0].cpu().numpy()
    ys = h * w
    uvs = ys // 4
    for sl, max_bias, min_exact in (
        (slice(0, ys), 0.02, 0.99),
        (slice(ys, ys + uvs), 0.10, 0.85),
        (slice(ys + uvs, ys + 2 * uvs), 0.10, 0.85),
    ):
        diff = np.abs(yuv_tr[sl].astype(np.int32) - yuv_sw[sl].astype(np.int32))
        bias = float(
            (yuv_tr[sl].astype(np.float64) - yuv_sw[sl].astype(np.float64)).mean()
        )
        assert int(diff.max()) <= 1
        assert abs(bias) < max_bias
        assert float((diff == 0).mean()) >= min_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "num_frames,height,width,fps,audio_spec",
    [
        (107, 384, 672, 24, (48000, 2)),
        (107, 384, 672, 24, None),
        (81, 480, 832, 16, None),
        (121, 512, 768, 25, (44100, 2)),
    ],
)
def test_parallel_gop_exact_fps_and_frame_count(
    tmp_path,
    monkeypatch,
    num_frames: int,
    height: int,
    width: int,
    fps: int,
    audio_spec: tuple[int, int] | None,
) -> None:
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.postprocess.video.ffmpeg.available_cpu_count",
        lambda: 32,
    )
    # Smooth motion clip so libx264 exercises B-frame reordering across GOPs.
    t_g = torch.linspace(0.0, 1.0, num_frames, device="cuda").view(1, num_frames, 1, 1)
    y_g = torch.linspace(0.0, 1.0, height, device="cuda").view(1, 1, height, 1)
    x_g = torch.linspace(0.0, 1.0, width, device="cuda").view(1, 1, 1, width)
    r = (0.5 + 0.4 * torch.sin(4.0 * x_g + 3.0 * t_g) * torch.cos(3.0 * y_g)).clamp(
        0.0, 1.0
    )
    g = (0.5 + 0.4 * torch.cos(3.0 * x_g - 2.0 * t_g) * torch.sin(5.0 * y_g)).clamp(
        0.0, 1.0
    )
    b = (0.5 + 0.4 * torch.sin(6.0 * (x_g + y_g) + t_g)).clamp(0.0, 1.0)
    frames = torch.cat([r, g, b], dim=0).contiguous()

    audio = None
    sample_rate = None
    if audio_spec is not None:
        sample_rate, channels = audio_spec
        audio = np.zeros(
            (channels, int(round(num_frames / float(fps) * sample_rate))),
            dtype=np.float32,
        )

    out_path = str(tmp_path / f"clip_{num_frames}_{fps}.mp4")
    enc = video_encoder.CudaVideoEncoder.open(
        out_path,
        device=frames.device,
        height=height,
        width=width,
        fps=fps,
        num_frames=num_frames,
        audio=audio,
        audio_sample_rate=sample_rate,
    )
    assert enc is not None
    assert enc._parallel_sink is not None
    enc.write(frames)
    enc.close()

    streams = _ffprobe_streams(out_path)
    video_streams = [s for s in streams if s["codec_type"] == "video"]
    audio_streams = [s for s in streams if s["codec_type"] == "audio"]
    assert len(video_streams) == 1
    vs = video_streams[0]
    assert int(vs["nb_frames"]) == num_frames
    assert _count_decoded_video_frames(out_path) == num_frames
    avg_rate = vs["avg_frame_rate"]
    num, den = (int(tok) for tok in avg_rate.split("/"))
    assert avg_rate == f"{fps}/1"
    assert abs(num / den - float(fps)) <= 1e-6
    if audio_spec is None:
        assert len(audio_streams) == 0
    else:
        assert len(audio_streams) == 1
        assert int(audio_streams[0]["sample_rate"]) == audio_spec[0]
        assert int(audio_streams[0]["channels"]) == audio_spec[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_parallel_gop_f0_psnr_matches_rgb24_baseline(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.postprocess.video.ffmpeg.available_cpu_count",
        lambda: 32,
    )
    num_frames, height, width, fps = 81, 480, 832, 16
    torch.manual_seed(7)
    t_g = torch.linspace(0.0, 1.0, num_frames, device="cuda").view(1, num_frames, 1, 1)
    y_g = torch.linspace(0.0, 1.0, height, device="cuda").view(1, 1, height, 1)
    x_g = torch.linspace(0.0, 1.0, width, device="cuda").view(1, 1, 1, width)
    r = (0.5 + 0.4 * torch.sin(5.0 * x_g + 2.0 * t_g) * torch.cos(4.0 * y_g)).clamp(
        0.0, 1.0
    )
    g = (0.5 + 0.4 * torch.cos(4.0 * x_g - 3.0 * t_g) * torch.sin(6.0 * y_g)).clamp(
        0.0, 1.0
    )
    b = (0.5 + 0.4 * torch.sin(7.0 * (x_g + y_g) + t_g)).clamp(0.0, 1.0)
    frames = (
        torch.cat([r, g, b], dim=0)
        + torch.randn(3, num_frames, height, width, device="cuda") * 0.02
    ).clamp(0.0, 1.0)

    rgb_u8 = (
        (frames * 255)
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 3, 0)
        .contiguous()
        .cpu()
        .numpy()
    )
    base_path = str(tmp_path / "base.mp4")
    from sglang.multimodal_gen.runtime.postprocess.video.ffmpeg import (
        cuda_video_ffmpeg_command,
    )

    subprocess.run(
        cuda_video_ffmpeg_command(
            base_path,
            width=width,
            height=height,
            fps=fps,
            crf=25,
            x264_preset="fast",
            wav_path=None,
            input_pix_fmt="rgb24",
        ),
        input=rgb_u8.tobytes(),
        capture_output=True,
        check=True,
    )

    pgop_path = str(tmp_path / "pgop.mp4")
    enc = video_encoder.CudaVideoEncoder.open(
        pgop_path,
        device=frames.device,
        height=height,
        width=width,
        fps=fps,
        num_frames=num_frames,
    )
    assert enc is not None and enc._parallel_sink is not None
    enc.write(frames)
    enc.close()

    def _read_f0(path: str) -> np.ndarray:
        proc = subprocess.run(
            [
                x264.resolve_ffmpeg_exe(),
                "-i",
                path,
                "-vframes",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.uint8).astype(np.float64)

    f0_base = _read_f0(base_path)
    f0_pgop = _read_f0(pgop_path)
    mse = float(np.mean((f0_base - f0_pgop) ** 2))
    psnr = 10.0 * np.log10(255.0**2 / max(mse, 1e-12))
    mad = float(np.mean(np.abs(f0_base - f0_pgop)))
    assert psnr >= 43.0, f"f0 PSNR {psnr:.2f} dB < 43.0 dB (MAD={mad:.3f})"
    assert mad < 1.2, f"f0 MAD {mad:.3f} >= 1.2"
